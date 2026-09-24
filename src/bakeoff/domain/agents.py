"""The agent loop A5 and A6 share: tools, the calls a model makes, what each call returned, and the
conversation the model is shown.

ARCHITECTURE 6.3 deferred these until A5 and A6 existed, and both arms are the same loop around
different tools: the model sees the question, the tools and every earlier call with its output
(`arms.a6_agent.tool_output_delivery = inline_in_context`), and names the next call, until it
calls `finish`, the call budget runs out, or the next call would not fit the model's window.

The conversation is written here rather than in the served model's adapter for the reason the
verdict prompt is written in `prompts.py`: an arm counts it against the window and the adapter
sends it, and two copies would let the count describe a conversation nobody sent.

Each loop is also kept whole (`AgentLoopLog`): every call, what it returned, what asking the model
for it cost, and why the loop stopped. A case's cost is every call it made to the served model,
the loop's as well as the verdict's, and the log is where the loop's is counted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final, Literal

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolValue

AGENT_PROMPT_ID: Final = "agent-prompt-v1"
"""Names the wording the agent is shown: `build_agent_conversation` below and the tools each agent
arm declares. Nothing else puts that wording in the config hash, so A5 and A6 each require their
`agent_prompt` option to equal it (`require_agent_prompt`). Change it with the wording: a plan
written for the old wording is then refused rather than pooled with the new."""

AGENT_PROMPT_OPTION: Final = "agent_prompt"
CONTEXT_WINDOW_OPTION: Final = "context_window_tokens"

FINISH_TOOL: Final = "finish"
UNREADABLE_CALL: Final = "unreadable_call"
"""What a model's reply becomes when no call can be read out of it. It still spends a call: a
model that cannot keep to the call format pays for it in its budget, not in a crash, and is told
why, so the budget is not spent repeating the same mistake."""

CALL_TOOL_KEY: Final = "tool"
CALL_ARGUMENTS_KEY: Final = "arguments"
"""The two keys of the one JSON object a call is written as: the instructions name them and the
served model's adapter reads them, so both take them from here."""

_EVENT_ID_SEPARATOR = re.compile(r"[\s,]+")
_EVENT_ID_WRAPPING = "[]\"'`"

type AgentRole = Literal["system", "user", "assistant"]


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
    unreadable_because: str | None = None
    """Why no call could be read from the model's reply; set only on an `unreadable_call`. The
    arm answers with it (`answer_to_a_call_no_tool_takes`), so the model is told what to correct
    rather than only that its call was not one. Never shown as part of the call itself."""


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


@dataclass(frozen=True, slots=True)
class AgentMessage:
    """One message of the conversation, in the roles every chat server names."""

    role: AgentRole
    content: str


@dataclass(frozen=True, slots=True)
class ModelCost:
    """What asking the served model cost, in the two currencies a verdict table counts: the tokens
    it read and wrote, and the seconds it held the card for (ARCHITECTURE 20)."""

    input_token_count: int
    output_token_count: int
    gpu_seconds: float
    """The call's wall clock: a local model owns the device for the whole call."""

    @classmethod
    def total_of(cls, costs: Iterable[ModelCost]) -> ModelCost:
        """Every one of `costs` added up: cost is additive, where latency is an experience."""
        counted = tuple(costs)
        return cls(
            input_token_count=sum(cost.input_token_count for cost in counted),
            output_token_count=sum(cost.output_token_count for cost in counted),
            gpu_seconds=sum(cost.gpu_seconds for cost in counted),
        )


NO_MODEL_COST: Final = ModelCost(input_token_count=0, output_token_count=0, gpu_seconds=0.0)


@dataclass(frozen=True, slots=True)
class AgentReply:
    """The call the agent model named, and what asking it for the call cost."""

    call: ToolCall
    cost: ModelCost


class LoopStop(Enum):
    """Why an agent loop handed over what it did."""

    FINISHED = "finished"
    """The agent called `finish` and the arm accepted it."""
    CALL_BUDGET_SPENT = "call_budget_spent"
    """Every call the budget allows was made without an accepted `finish`."""
    WINDOW_FULL = "window_full"
    """The next call would not have fit the model's window; handed over as if the budget ran out."""


@dataclass(frozen=True, slots=True)
class LoggedCall:
    """One call of an agent loop as a run keeps it."""

    call: ToolCall
    tool_output: str | None
    """What the tool returned, a refusal or an error included; the model was shown it unless the
    loop ended on this call. None for a `finish` that returns nothing, as A6's does."""
    cost: ModelCost | None
    """What asking the model for this call cost. None for a call the arm made itself, which asked
    no model: A6's forced first search."""


@dataclass(frozen=True, slots=True)
class AgentLoopLog:
    """Everything one query's agent loop did: each call, what it returned and cost, why the loop
    stopped, and what the arm handed over and refused.

    What `arms.a5_text_to_query.log_every_query` asks a run to keep, kept for A6 as well: a verdict
    reached on no evidence says nothing about why without it. Carried on the retrieval it
    explains, and written into the mode-E run beside the verdicts.
    """

    query_id: str
    question: str
    calls: tuple[LoggedCall, ...]
    stopped_because: LoopStop
    handed_over_event_ids: tuple[str, ...]
    refused_event_ids: tuple[str, ...]
    """What the agent chose that the arm would not hand over: ids A6 was never shown, and ids
    A5's query made up that the rung does not hold. Counted, so that an agent copying ids wrongly
    shows as that rather than as an arm that found nothing."""

    @property
    def model_cost(self) -> ModelCost:
        """Every call the loop asked the model for, added up."""
        return ModelCost.total_of(call.cost for call in self.calls if call.cost is not None)


def finish_tool(argument_name: str, argument_meaning: str) -> ToolSpecification:
    return ToolSpecification(
        name=FINISH_TOOL,
        description="End the search and hand over what answers the question.",
        parameters={argument_name: argument_meaning},
    )


def build_agent_conversation(transcript: AgentTranscript) -> tuple[AgentMessage, ...]:
    """What the model is shown before it names its next call: how to call and with which tools,
    the question, then each earlier call beside what it returned and how many calls were left.

    Each message depends only on its own turn and position, so a longer transcript is this one's
    messages with more after them. Its wording is `AGENT_PROMPT_ID`'s.
    """
    tools = "\n".join(
        f"- {tool.name}("
        + ", ".join(f"{name}: {meaning}" for name, meaning in tool.parameters.items())
        + f"): {tool.description}"
        for tool in transcript.tools
    )
    call_format = json.dumps(
        {CALL_TOOL_KEY: "<name>", CALL_ARGUMENTS_KEY: {"<argument>": "<text>"}}
    )
    instructions = (
        "You answer a SOC analyst's question about security logs by calling tools, one call per "
        f"reply. Reply with exactly one JSON object and nothing else: {call_format}. Every "
        f"argument is text.\nTools:\n{tools}"
    )
    messages = [AgentMessage("system", instructions), AgentMessage("user", transcript.question)]
    for position, turn in enumerate(transcript.turns, start=1):
        calls_left = transcript.calls_left + len(transcript.turns) - position
        messages += [
            AgentMessage("assistant", render_call(turn.call)),
            AgentMessage(
                "user",
                f"Output of {turn.call.tool_name}:\n{turn.tool_output}\n\nCalls left: {calls_left}",
            ),
        ]
    return tuple(messages)


def render_call(call: ToolCall) -> str:
    """A call as the model is shown having made it: the one JSON object it was asked to write."""
    return json.dumps({CALL_TOOL_KEY: call.tool_name, CALL_ARGUMENTS_KEY: dict(call.arguments)})


def answer_to_a_call_no_tool_takes(call: ToolCall, tools: Sequence[ToolSpecification]) -> str:
    """What an arm answers a call none of its tools takes: one naming a tool it does not have, or
    a reply no call could be read from, answered with the reason so the next reply can fix it."""
    names = ", ".join(tool.name for tool in tools)
    if call.unreadable_because is not None:
        return (
            f"No call could be read from your reply: {call.unreadable_because}. Reply with "
            f"exactly one JSON object calling one of: {names}."
        )
    return f"No tool {call.tool_name!r}. Call one of: {names}, as one JSON object."


def count_conversation_tokens(
    transcript: AgentTranscript, count_tokens: Callable[[str], int]
) -> int:
    """The tokens of every message `build_agent_conversation` holds, as the model's tokeniser
    counts them.

    The chat template's markers, a few tokens around each message, are not counted: no port can
    count them. They come out of the room the window keeps for the reply, never past the window,
    and a whole call budget's worth of them is far below `generator.max_output_tokens`.
    """
    return sum(count_tokens(message.content) for message in build_agent_conversation(transcript))


def require_conversation_token_limit(
    arm_id: str, options: Mapping[str, ProtocolValue], reserved_output_tokens: int
) -> int:
    """The most tokens a conversation may hold when it is sent: the model's window, from the arm's
    `context_window_tokens` option, less the reply `generator.max_output_tokens` reserves room for.

    No default, for A0's reason: the window belongs to the model, and a guessed one would let the
    loop run on until the server refused a call, taking the run down with it.
    """
    window_tokens = require_positive_count(options, arm_id, CONTEXT_WINDOW_OPTION)
    limit_tokens = window_tokens - reserved_output_tokens
    if limit_tokens < 1:
        raise InvalidConfigurationError(
            f"{arm_id}: a context window of {window_tokens} leaves nothing for the conversation "
            f"once {reserved_output_tokens} output tokens are reserved"
        )
    return limit_tokens


def require_agent_prompt(arm_id: str, options: Mapping[str, ProtocolValue]) -> None:
    """Refuses options written for other wording than this code shows the agent.

    Arm options enter the run's config hash, and nothing else about the agent's wording does, so
    this option is how a change of wording becomes a change of hash.
    """
    named = options.get(AGENT_PROMPT_OPTION)
    if named != AGENT_PROMPT_ID:
        raise InvalidConfigurationError(
            f"{arm_id}.{AGENT_PROMPT_OPTION} is {named!r}; this code shows the agent "
            f"{AGENT_PROMPT_ID!r}, and a run under other wording is a different run"
        )


def require_positive_count(settings: Mapping[str, ProtocolValue], path: str, key: str) -> int:
    """`settings[key]` as a whole number of at least one, or a refusal naming `path.key`."""
    value = settings.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidConfigurationError(f"{path}.{key} is {value!r}, not a positive count")
    return value


def event_ids_named_in(text: str) -> tuple[str, ...]:
    """The event ids a `finish` call lists, separated by commas or spaces, first mention kept.

    Each id is read without the brackets or quotes around it. A6 shows an event as `[id] text`,
    and an agent that copies `[id]` into `finish` would otherwise name no event it was shown, and
    the arm would hand over nothing with nothing to say why.
    """
    event_ids = (part.strip(_EVENT_ID_WRAPPING) for part in _EVENT_ID_SEPARATOR.split(text))
    return tuple(dict.fromkeys(event_id for event_id in event_ids if event_id))
