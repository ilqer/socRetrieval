"""The real generators, tested after (ARCHITECTURE section 13) against what they speak to.

The served ones are put to a real HTTP server on the loopback address answering as an
OpenAI-compatible endpoint would (`completion_server`), so the request, the timeout and the reading
of `usage` all run for real; the two-call one is answered its notes and its verdict in turn. The
manual path is driven through a whole round: prompts written, replies pasted, replies read back.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.local_server_generator import LocalServerGenerator
from bakeoff.adapters.manual_transcript_generator import ManualTranscriptGenerator, case_id_of
from bakeoff.adapters.notes_then_verdict_generator import NotesThenVerdictGenerator
from bakeoff.adapters.openai_compatible_chat import LocalServerOptions
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    GeneratorUnavailableError,
    VerdictSchemaViolationError,
)
from bakeoff.domain.prompts import Prompt, event_notes_prompt, prompt_with_event_notes
from bakeoff.domain.verdicts import VerdictClassification
from completion_server import REPLY, CompletionServer, completion_saying
from fake_token_counter import FakeTokenCounter
from query_builders import make_query
from stepping_clock import SteppingClock

PROMPT = Prompt(system_text="rules", user_text="Question: which address?")


@pytest.fixture
def completion_server() -> Iterator[CompletionServer]:
    server = CompletionServer()
    yield server
    server.close()


def served_options(url: str, reasoning_effort: str | None = None) -> LocalServerOptions:
    return LocalServerOptions(
        base_url=url,
        model="qwen3-8b",
        temperature=0.0,
        max_output_tokens=4000,
        timeout_seconds=5.0,
        reasoning_effort=reasoning_effort,
    )


def local_generator(url: str, reasoning_effort: str | None = None) -> LocalServerGenerator:
    return LocalServerGenerator(served_options(url, reasoning_effort), SteppingClock())


def test_the_local_server_is_sent_the_prompt_at_the_protocols_settings(
    completion_server: CompletionServer,
) -> None:
    result = local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    (request,) = completion_server.requests
    body = request["body"]
    assert request["path"] == "/v1/chat/completions"
    assert isinstance(body, dict)
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 4000
    assert body["messages"] == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "Question: which address?"},
    ]
    assert result.verdict.has_abstained is True
    assert result.verdict.classification is VerdictClassification.BENIGN


def test_the_token_counts_are_the_servers_own(completion_server: CompletionServer) -> None:
    result = local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert (result.input_token_count, result.output_token_count) == (321, 45)
    assert result.provider == "local-server"
    assert result.model_version == "qwen3-8b reasoning_effort=server-default"
    assert result.generation_latency_ms == pytest.approx(250.0)


def test_a_server_that_reports_no_usage_is_refused_rather_than_estimated_for(
    completion_server: CompletionServer,
) -> None:
    completion_server.completion = {
        "choices": [{"message": {"role": "assistant", "content": REPLY}}]
    }

    with pytest.raises(GeneratorUnavailableError, match="never estimated"):
        local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)


def test_a_server_that_answers_with_an_error_is_named(
    completion_server: CompletionServer,
) -> None:
    completion_server.status = 503

    with pytest.raises(GeneratorUnavailableError, match="503"):
        local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)


@pytest.mark.parametrize(
    ("raw_response", "failure"),
    [
        (b"", "RemoteDisconnected"),
        (
            b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\n"
            b'{"choices": [',
            "IncompleteRead(13 bytes read, 187 more expected)",
        ),
        (b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\n\xff\xfe", "UnicodeDecodeError"),
    ],
    ids=["closed before answering", "closed mid-body", "body not utf-8"],
)
def test_a_server_that_breaks_off_its_reply_is_named_as_unavailable(
    completion_server: CompletionServer, raw_response: bytes, failure: str
) -> None:
    completion_server.raw_response = raw_response

    with pytest.raises(GeneratorUnavailableError) as raised:
        local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert str(raised.value).startswith(f"{completion_server.url}: no completion (")
    assert failure in str(raised.value)


def test_a_reply_cut_off_at_the_output_cap_is_refused_rather_than_read(
    completion_server: CompletionServer,
) -> None:
    """The content here would read as a verdict: only the reason the server stopped refuses it."""
    completion_server.completion = {
        "choices": [
            {"message": {"role": "assistant", "content": REPLY}, "finish_reason": "length"}
        ],
        "usage": {"prompt_tokens": 321, "completion_tokens": 4000},
    }

    with pytest.raises(
        VerdictSchemaViolationError, match="PL-1: the server ended the reply for 'length'"
    ):
        local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)


def test_a_server_that_does_not_say_why_it_stopped_is_still_read(
    completion_server: CompletionServer,
) -> None:
    completion_server.completion = {
        "choices": [{"message": {"role": "assistant", "content": REPLY}}],
        "usage": {"prompt_tokens": 321, "completion_tokens": 45},
    }

    result = local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert result.verdict.has_abstained is True


def test_a_reply_off_the_schema_from_the_server_is_refused(
    completion_server: CompletionServer,
) -> None:
    completion_server.completion = {
        "choices": [{"message": {"role": "assistant", "content": "It is malicious."}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }

    with pytest.raises(VerdictSchemaViolationError, match="PL-1"):
        local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)


def manual_generator(directory: Path) -> ManualTranscriptGenerator:
    return ManualTranscriptGenerator(
        directory,
        cases_per_batch=2,
        model_version="hosted chat, 2026-09-24",
        token_counter=FakeTokenCounter(),
    )


def test_a_case_with_no_reply_writes_its_prompt_and_says_where_the_reply_goes(
    tmp_path: Path,
) -> None:
    with pytest.raises(AwaitingManualResponseError, match="batch-000.json"):
        manual_generator(tmp_path).generate(make_query("PL-1"), PROMPT)

    written = (tmp_path / "prompts" / "batch-000.md").read_text(encoding="utf-8")
    assert f"## {case_id_of(make_query('PL-1'), PROMPT)}" in written
    assert "Question: which address?" in written


def test_cases_fill_a_batch_before_the_next_one_starts(tmp_path: Path) -> None:
    generator = manual_generator(tmp_path)
    for query_id in ("PL-1", "PL-2", "PL-3"):
        with pytest.raises(AwaitingManualResponseError):
            generator.generate(make_query(query_id), PROMPT)

    assert "## PL-2" in (tmp_path / "prompts" / "batch-000.md").read_text(encoding="utf-8")
    assert "## PL-3" in (tmp_path / "prompts" / "batch-001.md").read_text(encoding="utf-8")


def test_a_pasted_reply_is_read_on_the_next_run_and_counted_in_tokens(tmp_path: Path) -> None:
    with pytest.raises(AwaitingManualResponseError):
        manual_generator(tmp_path).generate(make_query("PL-1"), PROMPT)
    responses = tmp_path / "responses"
    responses.mkdir()
    case_id = case_id_of(make_query("PL-1"), PROMPT)
    (responses / "batch-000.json").write_text(json.dumps({case_id: REPLY}), encoding="utf-8")

    result = manual_generator(tmp_path).generate(make_query("PL-1"), PROMPT)

    assert result.verdict.has_abstained is True
    assert result.input_token_count == len(PROMPT.full_text.split())
    assert result.output_token_count == len(REPLY.split())
    assert result.generation_latency_ms == 0.0
    assert result.model_version == "hosted chat, 2026-09-24"


def test_a_pasted_reply_off_the_schema_fails_loudly(tmp_path: Path) -> None:
    responses = tmp_path / "responses"
    responses.mkdir()
    case_id = case_id_of(make_query("PL-1"), PROMPT)
    (responses / "batch-000.json").write_text(json.dumps({case_id: "malicious"}), encoding="utf-8")

    with pytest.raises(VerdictSchemaViolationError, match="PL-1"):
        manual_generator(tmp_path).generate(make_query("PL-1"), PROMPT)


def test_one_query_put_to_two_arms_is_two_cases() -> None:
    """Each arm hands over its own evidence, so one query id names two different prompts."""
    other_prompt = Prompt(system_text="rules", user_text="Question: which address? [e9] other")

    assert case_id_of(make_query("PL-1"), PROMPT) != case_id_of(make_query("PL-1"), other_prompt)
    assert case_id_of(make_query("PL-1"), PROMPT).startswith("PL-1#")


def test_a_reasoning_effort_is_sent_and_recorded_with_the_model(
    completion_server: CompletionServer,
) -> None:
    """Thinking or not changes what is measured as much as the model does, so a run records it."""
    result = local_generator(completion_server.url, "none").generate(make_query("PL-1"), PROMPT)

    (request,) = completion_server.requests
    assert isinstance(request["body"], dict)
    assert request["body"]["reasoning_effort"] == "none"
    assert result.model_version == "qwen3-8b reasoning_effort=none"


def test_no_reasoning_effort_sends_none_and_leaves_the_servers_default(
    completion_server: CompletionServer,
) -> None:
    local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    (request,) = completion_server.requests
    assert isinstance(request["body"], dict)
    assert "reasoning_effort" not in request["body"]


# ---- two calls a case: notes on the events, then the verdict ----------------------------------


NOTES = "- [e2] carol logged on from 10.0.0.9 after four failed attempts"
NOTES_TAKEN = completion_saying(NOTES, prompt_tokens=100, completion_tokens=30)


def two_stage_generator(url: str, reasoning_effort: str | None = None) -> NotesThenVerdictGenerator:
    return NotesThenVerdictGenerator(served_options(url, reasoning_effort), SteppingClock())


def test_two_stages_take_notes_then_put_them_to_the_verdict_call(
    completion_server: CompletionServer,
) -> None:
    completion_server.replies_in_turn = [NOTES_TAKEN]

    result = two_stage_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    notes_call, verdict_call = completion_server.request_bodies()
    notes_prompt = event_notes_prompt(PROMPT)
    assert notes_call["messages"] == [
        {"role": "system", "content": notes_prompt.system_text},
        {"role": "user", "content": PROMPT.user_text},
    ]
    assert verdict_call["messages"] == [
        {"role": "system", "content": PROMPT.system_text},
        {"role": "user", "content": prompt_with_event_notes(PROMPT, NOTES).user_text},
    ]
    assert result.verdict.has_abstained is True
    assert {call["temperature"] for call in (notes_call, verdict_call)} == {0.0}


def test_two_stages_cost_both_calls(completion_server: CompletionServer) -> None:
    """Cost is additive (ARCHITECTURE 20): each call's own usage, and each call's wall clock."""
    completion_server.replies_in_turn = [NOTES_TAKEN]

    result = two_stage_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert (result.input_token_count, result.output_token_count) == (100 + 321, 30 + 45)
    assert result.generation_latency_ms == pytest.approx(250.0 + 250.0)
    assert result.provider == "local-server"


def test_two_stages_are_a_model_identity_of_their_own(completion_server: CompletionServer) -> None:
    """The identity enters the config hash, so a two-call run never pools with a one-call run."""
    completion_server.replies_in_turn = [NOTES_TAKEN]
    generator = two_stage_generator(completion_server.url, "none")

    result = generator.generate(make_query("PL-1"), PROMPT)

    assert result.model_version == generator.model_version
    assert generator.model_version == (
        "qwen3-8b reasoning_effort=none verdict_stages=2 notes=event-notes-v1"
    )
    assert generator.model_version != local_generator(completion_server.url, "none").model_version


def test_notes_the_server_cut_off_are_refused_before_the_verdict_call(
    completion_server: CompletionServer,
) -> None:
    completion_server.replies_in_turn = [
        completion_saying(NOTES, completion_tokens=4000, finish_reason="length")
    ]

    with pytest.raises(VerdictSchemaViolationError, match="PL-1: the server ended the notes"):
        two_stage_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert len(completion_server.requests) == 1


def test_a_verdict_refused_after_its_notes_says_what_the_notes_cost(
    completion_server: CompletionServer,
) -> None:
    """The run scores it as the case's unreadable reply, and adds the notes' cost to it."""
    completion_server.replies_in_turn = [NOTES_TAKEN, completion_saying("It is malicious.")]

    with pytest.raises(VerdictSchemaViolationError, match="PL-1") as refused:
        two_stage_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert refused.value.earlier_input_token_count == 100
    assert refused.value.earlier_output_token_count == 30


def test_notes_reach_the_verdict_call_without_their_reasoning_block(
    completion_server: CompletionServer,
) -> None:
    completion_server.replies_in_turn = [
        completion_saying(f"<think>which events?</think>\n{NOTES}")
    ]

    two_stage_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    _, verdict_call = completion_server.request_bodies()
    assert verdict_call["messages"] == [
        {"role": "system", "content": PROMPT.system_text},
        {"role": "user", "content": prompt_with_event_notes(PROMPT, NOTES).user_text},
    ]


# ---- P(malicious) from the server's token log probabilities -----------------------------------


VALUE_START = REPLY.index('"benign"') + 1
REPLY_TOKENS = (REPLY[:VALUE_START], "ben", "ign", REPLY[VALUE_START + len("benign") :])
"""`REPLY` as a server's tokens, the label's first token on its own."""
CHANCES_AT_THE_LABEL = {"ben": 0.7, "mal": 0.25, "un": 0.05}


def with_logprobs(
    completion: Mapping[str, object], pieces: Sequence[str], listed_at: int
) -> dict[str, object]:
    """`completion` with `choices[0].logprobs` as the OpenAI API shapes it: each piece written
    for sure, except at `listed_at`, where `CHANCES_AT_THE_LABEL` are listed."""
    content = []
    for index, piece in enumerate(pieces):
        listed = CHANCES_AT_THE_LABEL if index == listed_at else {piece: 1.0}
        content.append(
            {
                "token": piece,
                "logprob": math.log(listed[piece]),
                "bytes": list(piece.encode("utf-8")),
                "top_logprobs": [
                    {"token": token, "logprob": math.log(chance), "bytes": []}
                    for token, chance in listed.items()
                ],
            }
        )
    choices = completion["choices"]
    assert isinstance(choices, list)
    return {**completion, "choices": [{**choices[0], "logprobs": {"content": content}}]}


def asking_generator(url: str) -> LocalServerGenerator:
    return LocalServerGenerator(replace(served_options(url), top_logprobs=5), SteppingClock())


def test_log_probabilities_are_asked_for_only_when_the_run_asks(
    completion_server: CompletionServer,
) -> None:
    """A run that does not ask sends what every run sent before."""
    local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)
    asking_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    plain_call, asking_call = completion_server.request_bodies()
    assert not {"logprobs", "top_logprobs"} & set(plain_call)
    assert (asking_call["logprobs"], asking_call["top_logprobs"]) == (True, 5)
    assert {key: value for key, value in asking_call.items() if "logprobs" not in key} == plain_call


def test_the_malicious_probability_is_read_at_the_label_and_changes_nothing_else(
    completion_server: CompletionServer,
) -> None:
    assert "".join(REPLY_TOKENS) == REPLY
    completion_server.replies_in_turn = [
        with_logprobs(completion_server.completion, REPLY_TOKENS, 1)
    ]

    asked = asking_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)
    plain = local_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert asked.malicious_probability == pytest.approx(0.25 / (0.25 + 0.7))
    assert replace(asked, malicious_probability=None) == plain
    assert asked.verdict.classification is VerdictClassification.BENIGN


def test_a_server_that_sends_no_log_probabilities_leaves_the_probability_out(
    completion_server: CompletionServer,
) -> None:
    result = asking_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert result.malicious_probability is None
    assert result.verdict.has_abstained is True


@pytest.mark.parametrize(
    "logprobs",
    [
        {"content": [{"token": "ben"}]},
        {"content": [{"token": "ben", "logprob": -0.1, "top_logprobs": [{"logprob": -0.1}]}]},
        {"content": "ben"},
        [],
    ],
    ids=["no logprob", "an alternative with no token", "content not a list", "not an object"],
)
def test_log_probabilities_in_a_shape_not_known_are_left_out_and_the_reply_still_read(
    completion_server: CompletionServer, logprobs: object
) -> None:
    """They are an extra the verdict never rests on, so they never fail a reply."""
    choices = completion_server.completion["choices"]
    assert isinstance(choices, list)
    completion_server.completion = {
        **completion_server.completion,
        "choices": [{**choices[0], "logprobs": logprobs}],
    }

    result = asking_generator(completion_server.url).generate(make_query("PL-1"), PROMPT)

    assert result.malicious_probability is None
    assert result.verdict.has_abstained is True


def test_two_stages_ask_for_log_probabilities_at_the_verdict_call_alone(
    completion_server: CompletionServer,
) -> None:
    """The label is written in the verdict call, so only that call is asked."""
    completion_server.replies_in_turn = [NOTES_TAKEN]
    completion_server.completion = with_logprobs(completion_server.completion, REPLY_TOKENS, 1)
    generator = NotesThenVerdictGenerator(
        replace(served_options(completion_server.url), top_logprobs=5), SteppingClock()
    )

    result = generator.generate(make_query("PL-1"), PROMPT)

    notes_call, verdict_call = completion_server.request_bodies()
    assert "logprobs" not in notes_call
    assert verdict_call["logprobs"] is True
    assert result.malicious_probability == pytest.approx(0.25 / 0.95)
