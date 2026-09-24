"""The agent model of A5 and A6, served on the box like the generator (`openai_compatible_chat`).

Calls are written as one JSON object per reply, `{"tool": "<name>", "arguments": {...}}`, rather
than through a server's own tool-calling support, which llama.cpp, Ollama and vLLM each implement
differently: one plain format keeps the arm the same whichever of them serves the model. Every
earlier call and its output goes back into the conversation (`tool_output_delivery =
inline_in_context`: redirecting tool output to files cost up to 37.9 points [2605.15184]).

The conversation is `domain/agents.py`'s, where the arms count it against the model's window, and
its wording is `AGENT_PROMPT_ID`'s; this adapter only sends it. A reply no call can be read from
becomes an `unreadable_call`, which spends a call and is answered with how to write one.
Temperature and output cap are the generator's (`generator.*`).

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
from bakeoff.domain.agents import (
    CALL_ARGUMENTS_KEY,
    CALL_TOOL_KEY,
    UNREADABLE_CALL,
    AgentTranscript,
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


class LocalServerAgentModel:
    """Fills `AgentModel`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, options: LocalServerOptions) -> None:
        self._options = options

    @property
    def model_id(self) -> str:
        return served_model_identity(self._options)

    def next_call(self, transcript: AgentTranscript) -> ToolCall:
        completion = complete_chat(
            self._options, conversation_of(transcript), asked_for=transcript.question[:60]
        )
        if completion.finish_reason not in (None, _FINISHED_AT_ITS_OWN_END):
            return _unreadable_call_keeping(_strip_closed_reasoning(completion.content))
        return read_call(completion.content)


def conversation_of(transcript: AgentTranscript) -> tuple[ChatMessage, ...]:
    return tuple(
        ChatMessage(message.role, message.content)
        for message in build_agent_conversation(transcript)
    )


def read_call(reply: str) -> ToolCall:
    """The one call a reply makes, or an `unreadable_call` keeping the reply.

    A reasoning block opened and never closed is a reply cut off before its call, whatever JSON
    its reasoning holds: a draft is not the call the model would have made.
    """
    text = _strip_closed_reasoning(reply)
    if _REASONING_BLOCK_OPENING in text:
        return _unreadable_call_keeping(text)
    fenced = _FENCED_BLOCK.search(text)
    if fenced is not None:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        payload = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        tool_name = payload.get(CALL_TOOL_KEY)
        arguments = payload.get(CALL_ARGUMENTS_KEY, {})
        if isinstance(tool_name, str) and isinstance(arguments, dict):
            return ToolCall(
                tool_name=tool_name,
                arguments={str(name): _as_text(value) for name, value in arguments.items()},
            )
    return _unreadable_call_keeping(text)


def _strip_closed_reasoning(reply: str) -> str:
    return _REASONING_BLOCK.sub("", reply).strip()


def _unreadable_call_keeping(text: str) -> ToolCall:
    return ToolCall(tool_name=UNREADABLE_CALL, arguments={"reply": text[:_REPLY_KEPT_CHARACTERS]})


def _as_text(value: object) -> str:
    """An argument as text. A list is joined with commas: served models often write `finish`'s
    ids as a JSON array although the prompt asks for text, and `str` would hand the arm
    `"['e1', 'e2']"`, which names no event, so the case would score zero with nothing to say why."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ", ".join(_as_text(item) for item in value)
    return json.dumps(value)
