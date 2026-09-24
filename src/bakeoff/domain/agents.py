"""The agent loop A5 and A6 share: tools, the calls a model makes, and what each call returned.

ARCHITECTURE 6.3 deferred these until A5 and A6 existed, and both arms are the same loop around
different tools: the model sees the question, the tools and every earlier call with its output
(`arms.a6_agent.tool_output_delivery = inline_in_context`), and names the next call, until it
calls `finish` or the call budget runs out.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

FINISH_TOOL: Final = "finish"
UNREADABLE_CALL: Final = "unreadable_call"
"""What a model's reply becomes when no call can be read out of it. It still spends a call: a
model that cannot keep to the call format pays for it in its budget, not in a crash."""

_EVENT_ID_SEPARATOR = re.compile(r"[\s,]+")


@dataclass(frozen=True, slots=True)
class ToolSpecification:
    name: str
    description: str
    parameters: Mapping[str, str]
    """Each argument the tool takes, and what it means."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    tool_name: str
    arguments: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AgentTurn:
    call: ToolCall
    tool_output: str


@dataclass(frozen=True, slots=True)
class AgentTranscript:
    """Everything the model is shown before it names its next call."""

    question: str
    tools: tuple[ToolSpecification, ...]
    turns: tuple[AgentTurn, ...]
    calls_left: int


def finish_tool(argument_name: str, argument_meaning: str) -> ToolSpecification:
    return ToolSpecification(
        name=FINISH_TOOL,
        description="End the search and hand over what answers the question.",
        parameters={argument_name: argument_meaning},
    )


def event_ids_named_in(text: str) -> tuple[str, ...]:
    """The event ids a `finish` call lists, separated by commas or spaces, first mention kept."""
    return tuple(dict.fromkeys(part for part in _EVENT_ID_SEPARATOR.split(text) if part))
