"""The served agent model of A5 and A6, tested after (ARCHITECTURE section 13) against a server.

The server is a real HTTP server on the loopback address answering as an OpenAI-compatible endpoint
would, so the conversation sent, the protocol's settings and the reading of the reply all run for
real. `read_call` is also tested on its own, over the replies a small served model actually writes,
and so are the two things the arms read off the same conversation: its token count and the ids a
`finish` call names.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from bakeoff.adapters.local_server_agent_model import LocalServerAgentModel, read_call
from bakeoff.adapters.openai_compatible_chat import LocalServerOptions
from bakeoff.domain.agents import (
    UNREADABLE_CALL,
    AgentTranscript,
    AgentTurn,
    ModelCost,
    ToolCall,
    ToolSpecification,
    count_conversation_tokens,
    event_ids_named_in,
    finish_tool,
)
from bakeoff.domain.errors import GeneratorUnavailableError
from stepping_clock import SteppingClock

QUESTION = "Which host did svc-backup log on to after its failed attempts?"
TOOLS = (
    ToolSpecification(
        name="bm25_search",
        description="Search the logs with BM25.",
        parameters={"query": "the words to search for", "results": "how many events to return"},
    ),
    finish_tool("event_ids", "the ids of the events that answer the question, comma-separated"),
)
SEARCH_CALL = '{"tool": "bm25_search", "arguments": {"query": "svc-backup logon"}}'


def completion_saying(content: str, finish_reason: str | None = None) -> dict[str, object]:
    """A completion as a server writes it; `finish_reason` is left out when None, as some servers
    leave it out."""
    choice: dict[str, object] = {"message": {"role": "assistant", "content": content}}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return {
        "model": "qwen3-8b",
        "choices": [choice],
        "usage": {"prompt_tokens": 321, "completion_tokens": 45},
    }


class CompletionServer:
    """Answers every POST with the completion it is told to, and keeps what it was sent."""

    def __init__(self) -> None:
        self.completion: Mapping[str, object] = completion_saying(SEARCH_CALL)
        self.requests: list[dict[str, object]] = []
        self.status = 200
        server = self

        class Endpoint(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
                length = int(self.headers["Content-Length"])
                server.requests.append(
                    {"path": self.path, "body": json.loads(self.rfile.read(length))}
                )
                body = json.dumps(server.completion).encode("utf-8")
                self.send_response(server.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_arguments: object) -> None:
                """Silent: the suite's output is the suite's."""

        self._http = HTTPServer(("127.0.0.1", 0), Endpoint)
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        self._thread = threading.Thread(
            target=self._http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def only_request_body(self) -> dict[str, object]:
        (request,) = self.requests
        body = request["body"]
        assert isinstance(body, dict)
        return body

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def completion_server() -> Iterator[CompletionServer]:
    server = CompletionServer()
    yield server
    server.close()


def served_agent(url: str) -> LocalServerAgentModel:
    return LocalServerAgentModel(
        LocalServerOptions(
            base_url=url,
            model="qwen3-8b",
            temperature=0.0,
            max_output_tokens=4000,
            timeout_seconds=5.0,
        ),
        SteppingClock(),
    )


def transcript_after_two_calls() -> AgentTranscript:
    """A budget of 5: two calls made, so 3 are left now, and 4 were left after the first."""
    return AgentTranscript(
        question=QUESTION,
        tools=TOOLS,
        turns=(
            AgentTurn(
                ToolCall("bm25_search", {"query": "svc-backup logon"}),
                "[e1] 4625 svc-backup failed to log on to WS-7",
            ),
            AgentTurn(
                ToolCall("bm25_search", {"query": "svc-backup WS-7", "results": "3"}),
                "[e2] 4624 svc-backup logged on to WS-7",
            ),
        ),
        calls_left=3,
    )


def test_the_model_is_shown_the_tools_the_question_and_every_earlier_call_with_its_output(
    completion_server: CompletionServer,
) -> None:
    served_agent(completion_server.url).next_call(transcript_after_two_calls())

    assert completion_server.only_request_body()["messages"] == [
        {
            "role": "system",
            "content": (
                "You answer a SOC analyst's question about security logs by calling tools, one "
                "call per reply. Reply with exactly one JSON object and nothing else: "
                '{"tool": "<name>", "arguments": {"<argument>": "<text>"}}. Every argument is '
                "text.\nTools:\n"
                "- bm25_search(query: the words to search for, results: how many events to "
                "return): Search the logs with BM25.\n"
                "- finish(event_ids: the ids of the events that answer the question, "
                "comma-separated): End the search and hand over what answers the question."
            ),
        },
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": SEARCH_CALL},
        {
            "role": "user",
            "content": (
                "Output of bm25_search:\n[e1] 4625 svc-backup failed to log on to WS-7\n\n"
                "Calls left: 4"
            ),
        },
        {
            "role": "assistant",
            "content": (
                '{"tool": "bm25_search", "arguments": {"query": "svc-backup WS-7", "results": "3"}}'
            ),
        },
        {
            "role": "user",
            "content": (
                "Output of bm25_search:\n[e2] 4624 svc-backup logged on to WS-7\n\nCalls left: 3"
            ),
        },
    ]


def test_a_transcript_with_no_calls_yet_is_the_system_message_and_the_question(
    completion_server: CompletionServer,
) -> None:
    transcript = AgentTranscript(question=QUESTION, tools=TOOLS, turns=(), calls_left=5)

    served_agent(completion_server.url).next_call(transcript)

    messages = completion_server.only_request_body()["messages"]
    assert isinstance(messages, list)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[1]["content"] == QUESTION


def test_the_server_is_asked_at_the_protocols_settings(
    completion_server: CompletionServer,
) -> None:
    served_agent(completion_server.url).next_call(transcript_after_two_calls())

    (request,) = completion_server.requests
    body = completion_server.only_request_body()
    assert request["path"] == "/v1/chat/completions"
    assert body["model"] == "qwen3-8b"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 4000
    assert body["stream"] is False


@pytest.mark.parametrize(
    "finish_reason",
    [pytest.param("stop", id="ended on its own"), pytest.param(None, id="server does not say")],
)
def test_the_call_in_the_servers_reply_is_the_next_call(
    completion_server: CompletionServer, finish_reason: str | None
) -> None:
    completion_server.completion = completion_saying(
        '<think>e2 is the logon.</think>\n{"tool": "finish", "arguments": {"event_ids": "e2"}}',
        finish_reason,
    )

    reply = served_agent(completion_server.url).next_call(transcript_after_two_calls())

    assert reply.call == ToolCall("finish", {"event_ids": "e2"})


def test_a_call_costs_the_servers_own_token_usage_and_the_time_it_took(
    completion_server: CompletionServer,
) -> None:
    """The loop's calls are part of what a case costs, and only the server can count them."""
    reply = served_agent(completion_server.url).next_call(transcript_after_two_calls())

    assert reply.cost == ModelCost(input_token_count=321, output_token_count=45, gpu_seconds=0.25)


def test_a_reply_cut_off_at_the_output_cap_is_unreadable_though_it_holds_a_whole_call(
    completion_server: CompletionServer,
) -> None:
    """A reasoning model cut off mid-thought can hold a finished draft; it is not the call. It
    cost what it cost all the same."""
    completion_server.completion = completion_saying(
        '<think>Search first.</think>\n{"tool": "finish", "arguments": {"event_ids": "e2"}}',
        "length",
    )

    reply = served_agent(completion_server.url).next_call(transcript_after_two_calls())

    assert reply.call == ToolCall(
        UNREADABLE_CALL,
        {"reply": '{"tool": "finish", "arguments": {"event_ids": "e2"}}'},
        unreadable_because="the server cut it off ('length') before it ended",
    )
    assert reply.cost.output_token_count == 45


def test_what_the_arms_count_is_what_the_server_is_sent(
    completion_server: CompletionServer,
) -> None:
    transcript = transcript_after_two_calls()

    served_agent(completion_server.url).next_call(transcript)

    messages = completion_server.only_request_body()["messages"]
    assert isinstance(messages, list)
    sent_characters = sum(len(message["content"]) for message in messages)
    assert count_conversation_tokens(transcript, len) == sent_characters


def test_a_conversation_is_counted_message_by_message() -> None:
    # The instructions, the question, and a call and its output for each of the two turns.
    assert count_conversation_tokens(transcript_after_two_calls(), lambda _text: 1) == 6


def test_the_model_id_is_the_name_the_server_knows_the_model_by() -> None:
    assert (
        served_agent("http://127.0.0.1:8080").model_id == "qwen3-8b reasoning_effort=server-default"
    )


def test_a_server_that_reports_no_usage_is_refused_rather_than_estimated_for(
    completion_server: CompletionServer,
) -> None:
    completion_server.completion = {
        "choices": [{"message": {"role": "assistant", "content": SEARCH_CALL}}]
    }

    with pytest.raises(GeneratorUnavailableError, match="never estimated"):
        served_agent(completion_server.url).next_call(transcript_after_two_calls())


def test_a_server_that_answers_with_an_error_is_named(
    completion_server: CompletionServer,
) -> None:
    completion_server.status = 503

    with pytest.raises(GeneratorUnavailableError, match="503"):
        served_agent(completion_server.url).next_call(transcript_after_two_calls())


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(SEARCH_CALL, id="plain json"),
        pytest.param(
            'One call, in {"tool", "arguments"} form:\n```json\n' + SEARCH_CALL + "\n```",
            id="in a json fence after prose with braces",
        ),
        pytest.param(
            '<think>Search first; {"tool": "finish"} comes later.</think>\n' + SEARCH_CALL,
            id="after a reasoning block with braces",
        ),
    ],
)
def test_a_call_is_read_from_the_ways_a_served_model_writes_one(reply: str) -> None:
    assert read_call(reply) == ToolCall("bm25_search", {"query": "svc-backup logon"})


def test_every_argument_value_is_read_as_text() -> None:
    call = read_call('{"tool": "bm25_search", "arguments": {"query": "svc-backup", "results": 5}}')

    assert call == ToolCall("bm25_search", {"query": "svc-backup", "results": "5"})


def test_a_call_without_arguments_is_read_as_having_none() -> None:
    assert read_call('{"tool": "finish"}') == ToolCall("finish", {})


@pytest.mark.parametrize(
    ("reply", "sql"),
    [
        pytest.param(
            '{"tool": "run_sql", "arguments": {"sql": "SELECT event_id\nFROM events\nWHERE 1=1"}}',
            "SELECT event_id\nFROM events\nWHERE 1=1",
            id="line breaks",
        ),
        pytest.param(
            '{"tool": "run_sql", "arguments": {"sql": "SELECT event_id\tFROM events"}}',
            "SELECT event_id\tFROM events",
            id="a tab",
        ),
    ],
)
def test_a_string_holding_raw_line_breaks_or_tabs_is_read_as_written(reply: str, sql: str) -> None:
    """Models write multi-line SQL with real line breaks; strict JSON refuses them, and the agent
    then spent its budget being told only that its call was not one."""
    assert read_call(reply) == ToolCall("run_sql", {"sql": sql})


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(SEARCH_CALL + "\nThe result will be {count}.", id="prose after it"),
        pytest.param("I fill in {count} once I know it:\n" + SEARCH_CALL, id="prose before it"),
    ],
)
def test_prose_with_braces_around_a_call_is_not_read(reply: str) -> None:
    assert read_call(reply) == ToolCall("bm25_search", {"query": "svc-backup logon"})


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        pytest.param(
            "I would search the logon events for svc-backup first.",
            "it holds no JSON object",
            id="prose",
        ),
        pytest.param(
            '[{"tool": "bm25_search", "arguments": {"query": "svc-backup"}}, '
            '{"tool": "finish", "arguments": {"event_ids": "e1"}}]',
            "it makes 2 calls, and a reply makes one",
            id="two calls in a json array",
        ),
        pytest.param(
            SEARCH_CALL + '\n{"tool": "finish", "arguments": {"event_ids": "e1"}}',
            "it makes 2 calls, and a reply makes one",
            id="two calls one after the other",
        ),
        pytest.param(
            '{"name": "bm25_search", "arguments": {"query": "svc-backup"}}',
            'no JSON object in it names a "tool"',
            id="no tool named",
        ),
        pytest.param(
            '{"tool": 7, "arguments": {"query": "svc-backup"}}',
            'its "tool" is not text',
            id="tool not text",
        ),
        pytest.param(
            '{"tool": "bm25_search", "arguments": ["svc-backup"]}',
            'its "arguments" is not an object of named arguments',
            id="arguments as a list",
        ),
        pytest.param(
            '{"tool": "bm25_search", "arguments": "svc-backup"}',
            'its "arguments" is not an object of named arguments',
            id="arguments as text",
        ),
    ],
)
def test_a_reply_no_call_can_be_read_from_is_an_unreadable_call_keeping_the_reply_and_why(
    reply: str, reason: str
) -> None:
    assert read_call(reply) == ToolCall(
        UNREADABLE_CALL, {"reply": reply}, unreadable_because=reason
    )


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param('{"tool": "run_sql", "arguments": {"sql": "SELECT \\d"}}', id="alone"),
        pytest.param(
            'Filling {count} in later: {"tool": "run_sql", "arguments": {"sql": "SELECT \\d"}}',
            id="after prose with braces",
        ),
    ],
)
def test_a_malformed_call_is_answered_with_the_json_readers_own_error(reply: str) -> None:
    """The error the call itself gave, not one from a brace in the prose before it: the one that
    read furthest into the reply."""
    call = read_call(reply)

    assert call.tool_name == UNREADABLE_CALL
    assert call.unreadable_because is not None
    assert call.unreadable_because.startswith("it is not valid JSON (Invalid \\escape")


def test_an_unreadable_reply_is_kept_only_up_to_its_first_500_characters() -> None:
    call = read_call("a" * 500 + "b" * 100)

    assert call.arguments == {"reply": "a" * 500}


def test_a_finish_call_listing_its_ids_as_a_json_array_still_names_each_id() -> None:
    call = read_call('{"tool": "finish", "arguments": {"event_ids": ["e1", "e2"]}}')

    assert event_ids_named_in(call.arguments["event_ids"]) == ("e1", "e2")


@pytest.mark.parametrize(
    "named",
    [
        pytest.param("[fox/vpn/auth.log:12], [fox/vpn/auth.log:13]", id="bracketed as shown"),
        pytest.param("['fox/vpn/auth.log:12', 'fox/vpn/auth.log:13']", id="a python list"),
        pytest.param('"fox/vpn/auth.log:12" `fox/vpn/auth.log:13`', id="quoted"),
        pytest.param(
            "fox/vpn/auth.log:12, [fox/vpn/auth.log:13] []", id="mixed, and an empty pair"
        ),
    ],
)
def test_finish_ids_are_read_without_the_brackets_or_quotes_around_them(named: str) -> None:
    assert event_ids_named_in(named) == ("fox/vpn/auth.log:12", "fox/vpn/auth.log:13")


def test_an_unreadable_reply_is_kept_without_its_reasoning_block() -> None:
    call = read_call("<think>" + "x" * 900 + "</think>I think the answer is e1")

    assert call.arguments == {"reply": "I think the answer is e1"}


DRAFT = '<think>Maybe {"tool": "finish", "arguments": {"event_ids": "e2"}} or'


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(DRAFT, id="never closed"),
        pytest.param("<think>Search first.</think>\n" + DRAFT, id="the second never closed"),
    ],
)
def test_a_draft_call_inside_an_unclosed_reasoning_block_is_not_read(reply: str) -> None:
    """Cut off before its call, whatever a server says about why it stopped. The closed block is
    removed from what is kept, as for any unreadable reply."""
    assert read_call(reply) == ToolCall(
        UNREADABLE_CALL,
        {"reply": DRAFT},
        unreadable_because="its reasoning block was never closed, so it ended before its call",
    )


def test_a_true_argument_is_the_json_spelling() -> None:
    assert read_call('{"tool": "t", "arguments": {"flag": true}}').arguments == {"flag": "true"}
