"""The agent model of A5 and A6, served on the box like the generator (`openai_compatible_chat`).

Calls are written as one JSON object per reply, `{"tool": "<name>", "arguments": {...}}`, rather
than through a server's own tool-calling support, which llama.cpp, Ollama and vLLM each implement
differently: one plain format keeps the arm the same whichever of them serves the model. Every
earlier call and its output goes back into the conversation (`tool_output_delivery =
inline_in_context`: redirecting tool output to files cost up to 37.9 points [2605.15184]).

The conversation is `domain/agents.py`'s, where the arms count it against the model's window, and
its wording is `AGENT_PROMPT_ID`'s; this adapter only sends it. A call is read wherever nothing
about it is unclear: a line break inside a string, as multi-line SQL has, and prose after the
call are both passed over. A reply no call can be read from becomes an `unreadable_call`, which
spends a call and is answered with why it could not be read, the JSON reader's own error where
there is one, so the model can fix its next reply rather than repeat the same one until its budget
is gone. Temperature and output cap are the generator's (`generator.*`).

A reply the server stopped for any reason but its own end (`finish_reason` other than `stop`,
typically `length` at the output cap) is never read, for the verdict path's reason
(`local_server_generator`): a reasoning model cut off mid-thought can hold a complete draft call
inside its reasoning, which would be run as the call it made. A server that sends no
`finish_reason` is still read, and for it `read_call`'s refusal of an unclosed reasoning block is
the remaining guard.
"""

from __future__ import annotations

import json
import re
from typing import Final

from bakeoff.adapters.openai_compatible_chat import (
    ChatMessage,
    LocalServerOptions,
    complete_chat,
    served_model_identity,
)
from bakeoff.application.ports import Clock
from bakeoff.domain.agents import (
    CALL_ARGUMENTS_KEY,
    CALL_TOOL_KEY,
    UNREADABLE_CALL,
    AgentReply,
    AgentTranscript,
    ModelCost,
    ToolCall,
    build_agent_conversation,
)

_FINISHED_AT_ITS_OWN_END: Final = "stop"
_REASONING_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_REASONING_BLOCK_OPENING = "<think>"
_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_REPLY_KEPT_CHARACTERS = 500
"""How much of an unreadable reply is kept in the transcript, for the model to see what it sent.
Kept after its reasoning block is removed, or a reasoning model would be shown only its thinking."""
_LENIENT_JSON = json.JSONDecoder(strict=False)
"""Reads a raw line break or tab inside a string as itself. Models write multi-line SQL with real
line breaks, which strict JSON refuses although nothing about the call is unclear."""


class LocalServerAgentModel:
    """Fills `AgentModel`; it is a Protocol, so nothing here imports it to implement it.

    Each reply's cost is the server's own token usage and the call's wall clock, measured as the
    generator measures its own; a reply that cannot be read cost the same and is counted the same.
    """

    def __init__(self, options: LocalServerOptions, clock: Clock) -> None:
        self._options = options
        self._clock = clock

    @property
    def model_id(self) -> str:
        return served_model_identity(self._options)

    def next_call(self, transcript: AgentTranscript) -> AgentReply:
        started_seconds = self._clock.monotonic_seconds()
        completion = complete_chat(
            self._options, conversation_of(transcript), asked_for=transcript.question[:60]
        )
        cost = ModelCost(
            input_token_count=completion.input_token_count,
            output_token_count=completion.output_token_count,
            gpu_seconds=self._clock.monotonic_seconds() - started_seconds,
        )
        if completion.finish_reason not in (None, _FINISHED_AT_ITS_OWN_END):
            call = _unreadable_call_keeping(
                _strip_closed_reasoning(completion.content),
                f"the server cut it off ({completion.finish_reason!r}) before it ended",
            )
            return AgentReply(call, cost)
        return AgentReply(read_call(completion.content), cost)


def conversation_of(transcript: AgentTranscript) -> tuple[ChatMessage, ...]:
    return tuple(
        ChatMessage(message.role, message.content)
        for message in build_agent_conversation(transcript)
    )


def read_call(reply: str) -> ToolCall:
    """The one call a reply makes, or an `unreadable_call` keeping the reply and saying why.

    A reasoning block opened and never closed is a reply cut off before its call, whatever JSON
    its reasoning holds: a draft is not the call the model would have made. Otherwise the call is
    the one whole JSON object in the reply that names a tool, and prose around it is not read,
    braces and all. A reply naming two calls is refused rather than half run: the model would be
    shown one output and take it for both.
    """
    text = _strip_closed_reasoning(reply)
    if _REASONING_BLOCK_OPENING in text:
        return _unreadable_call_keeping(
            text, "its reasoning block was never closed, so it ended before its call"
        )
    fenced = _FENCED_BLOCK.search(text)
    if fenced is not None:
        text = fenced.group(1).strip()
    objects, furthest_failure = _json_objects_in(text)
    calls = [payload for payload in objects if CALL_TOOL_KEY in payload]
    if len(calls) > 1:
        return _unreadable_call_keeping(text, f"it makes {len(calls)} calls, and a reply makes one")
    if not calls:
        return _unreadable_call_keeping(text, _why_no_call_is_in(objects, furthest_failure))
    (payload,) = calls
    tool_name = payload[CALL_TOOL_KEY]
    arguments = payload.get(CALL_ARGUMENTS_KEY, {})
    if not isinstance(tool_name, str):
        return _unreadable_call_keeping(text, f'its "{CALL_TOOL_KEY}" is not text')
    if not isinstance(arguments, dict):
        return _unreadable_call_keeping(
            text, f'its "{CALL_ARGUMENTS_KEY}" is not an object of named arguments'
        )
    return ToolCall(
        tool_name=tool_name,
        arguments={str(name): _as_text(value) for name, value in arguments.items()},
    )


def _json_objects_in(text: str) -> tuple[list[dict[str, object]], json.JSONDecodeError | None]:
    """Every whole JSON object in `text` that sits inside no other, in order, and the parse
    failure that read furthest into the text: a malformed call fails deeper than a brace in prose.

    Tried at each `{`, so prose before and after a call is passed over, and an object's own nested
    objects are not read again as objects of their own.
    """
    objects: list[dict[str, object]] = []
    furthest_failure: json.JSONDecodeError | None = None
    start = text.find("{")
    while start != -1:
        try:
            payload, end = _LENIENT_JSON.raw_decode(text, start)
        except json.JSONDecodeError as failure:
            if furthest_failure is None or failure.pos > furthest_failure.pos:
                furthest_failure = failure
            start = text.find("{", start + 1)
            continue
        objects.append(payload)
        start = text.find("{", end)
    return objects, furthest_failure


def _why_no_call_is_in(
    objects: list[dict[str, object]], furthest_failure: json.JSONDecodeError | None
) -> str:
    """The parse error first, as the JSON reader words it: it is what the model has to fix."""
    if furthest_failure is not None:
        return f"it is not valid JSON ({furthest_failure})"
    if objects:
        return f'no JSON object in it names a "{CALL_TOOL_KEY}"'
    return "it holds no JSON object"


def _strip_closed_reasoning(reply: str) -> str:
    return _REASONING_BLOCK.sub("", reply).strip()


def _unreadable_call_keeping(text: str, because: str) -> ToolCall:
    return ToolCall(
        tool_name=UNREADABLE_CALL,
        arguments={"reply": text[:_REPLY_KEPT_CHARACTERS]},
        unreadable_because=because,
    )


def _as_text(value: object) -> str:
    """An argument as text. A list is joined with commas: served models often write `finish`'s
    ids as a JSON array although the prompt asks for text, and `str` would hand the arm
    `"['e1', 'e2']"`, which names no event, so the case would score zero with nothing to say why."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ", ".join(_as_text(item) for item in value)
    return json.dumps(value)
