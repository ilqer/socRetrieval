"""The agent model of A5 and A6, served on the box like the generator (`openai_compatible_chat`).

Calls are written as one JSON object per reply, `{"tool": "<name>", "arguments": {...}}`, rather
than through a server's own tool-calling support, which llama.cpp, Ollama and vLLM each implement
differently: one plain format keeps the arm the same whichever of them serves the model. Every
earlier call and its output goes back into the conversation (`tool_output_delivery =
inline_in_context`: redirecting tool output to files cost up to 37.9 points [2605.15184]).

A reply no call can be read from becomes an `unreadable_call`, which spends a call and is answered
with how to write one. Temperature and output cap are the generator's (`generator.*`).
"""

from __future__ import annotations

import json
import re

from bakeoff.adapters.openai_compatible_chat import ChatMessage, LocalServerOptions, complete_chat
from bakeoff.domain.agents import UNREADABLE_CALL, AgentTranscript, ToolCall

_REASONING_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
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
        return self._options.model

    def next_call(self, transcript: AgentTranscript) -> ToolCall:
        completion = complete_chat(
            self._options, conversation_of(transcript), asked_for=transcript.question[:60]
        )
        return read_call(completion.content)


def conversation_of(transcript: AgentTranscript) -> tuple[ChatMessage, ...]:
    tools = "\n".join(
        f"- {tool.name}("
        + ", ".join(f"{name}: {meaning}" for name, meaning in tool.parameters.items())
        + f"): {tool.description}"
        for tool in transcript.tools
    )
    system = (
        "You answer a SOC analyst's question about security logs by calling tools, one call per "
        "reply. Reply with exactly one JSON object and nothing else: "
        '{"tool": "<name>", "arguments": {"<argument>": "<text>"}}. Every argument is text.\n'
        f"Tools:\n{tools}"
    )
    messages = [ChatMessage("system", system), ChatMessage("user", transcript.question)]
    for position, turn in enumerate(transcript.turns, start=1):
        calls_left = transcript.calls_left + len(transcript.turns) - position
        messages += [
            ChatMessage(
                "assistant",
                json.dumps({"tool": turn.call.tool_name, "arguments": dict(turn.call.arguments)}),
            ),
            ChatMessage(
                "user",
                f"Output of {turn.call.tool_name}:\n{turn.tool_output}\n\nCalls left: {calls_left}",
            ),
        ]
    return tuple(messages)


def read_call(reply: str) -> ToolCall:
    text = _REASONING_BLOCK.sub("", reply).strip()
    fenced = _FENCED_BLOCK.search(text)
    if fenced is not None:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        payload = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        tool_name = payload.get("tool")
        arguments = payload.get("arguments", {})
        if isinstance(tool_name, str) and isinstance(arguments, dict):
            return ToolCall(
                tool_name=tool_name,
                arguments={str(name): _as_text(value) for name, value in arguments.items()},
            )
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
