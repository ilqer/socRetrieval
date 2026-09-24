"""A6: an agent model searching the lexical index, one call at a time (BUILD-PLAN phase 6).

Frozen at `arms.a6_agent`: the first call is forced to `bm25_search(raw_question)`, each search
returns `results_per_call` events, the agent has `call_budget` calls, and every output goes back
into its context. Agent + BM25 scored 69.4 against a file-browsing agent's 36.9, and a raw agent
exhausted an 80-call budget on 31% of questions at full scale [2607.26497].

The index is A1's: the same rendered rung under the protocol's profile, so A6 against A1 measures
the loop, not a different index. What A6 hands over is what its `finish` call names, in that
order, and only events it was actually shown; naming an event it never saw is not retrieving it.
An agent that spends the whole budget hands over everything it saw, in the order it saw it.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import AgentModel, LexicalIndex, Retriever
from bakeoff.domain.agents import (
    FINISH_TOOL,
    AgentTranscript,
    AgentTurn,
    ToolCall,
    ToolSpecification,
    event_ids_named_in,
    finish_tool,
)
from bakeoff.domain.chunking import ChunkingOptions
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderedRung, RenderProfile
from bakeoff.domain.retrieval import (
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    event_ranking_from_documents,
)

ARM_ID = "a6_agent_bm25"
SEARCH_TOOL = "bm25_search"
FORCED_FIRST_CALL = "bm25_search(raw_question)"
INLINE_IN_CONTEXT = "inline_in_context"
_IMPLEMENTED = {"forced_first_call": FORCED_FIRST_CALL, "tool_output_delivery": INLINE_IN_CONTEXT}

TOOLS = (
    ToolSpecification(
        name=SEARCH_TOOL,
        description="Search the logs with BM25 and return the best-matching events.",
        parameters={"query": "the words to search for"},
    ),
    finish_tool("event_ids", "the ids of the events that answer the question, comma-separated"),
)


class AgentBm25Arm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        protocol = dependencies.protocol
        settings = protocol.require_mapping("arms.a6_agent")
        for key, implemented in _IMPLEMENTED.items():
            if settings.get(key) != implemented:
                raise InvalidConfigurationError(
                    f"arms.a6_agent.{key} is {settings.get(key)!r}; this arm implements "
                    f"{implemented}"
                )
        self._results_per_call = _whole_number(settings, "results_per_call")
        self._call_budget = _whole_number(settings, "call_budget")
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._new_lexical_index = dependencies.new_lexical_index
        self._agent: AgentModel = dependencies.new_agent_model(options)
        self._options = dict(options)
        self._render_profile = RenderProfile.from_protocol(protocol)
        self._chunking = ChunkingOptions.from_protocol(protocol)
        self._rung = RenderedRung.of((), self._render_profile, self._chunking)
        self._index: LexicalIndex | None = None
        self.turns_by_query_id: dict[str, tuple[AgentTurn, ...]] = {}
        """Every call and output per query, kept so a run can log what the agent did."""

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        events = tuple(self._event_store.read(corpus_slice))
        self._rung = RenderedRung.of(events, self._render_profile, self._chunking)
        self._index = self._new_lexical_index(self._options)
        return self._index.build(self._rung.indexed_documents())

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:  # noqa: ARG002
        """`depth` is not A6's to honour: it hands over what it chose (protocol 4.1)."""
        if self._index is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is nothing to search")
        started_seconds = self._clock.monotonic_seconds()
        seen: dict[str, None] = {}
        first = ToolCall(SEARCH_TOOL, {"query": query.text})
        turns = [AgentTurn(first, self._search(query.text, seen))]
        chosen: tuple[str, ...] | None = None
        while len(turns) < self._call_budget:
            call = self._agent.next_call(
                AgentTranscript(query.text, TOOLS, tuple(turns), self._call_budget - len(turns))
            )
            if call.tool_name == FINISH_TOOL:
                chosen = event_ids_named_in(call.arguments.get("event_ids", ""))
                break
            turns.append(AgentTurn(call, self._answer(call, seen)))
        self.turns_by_query_id[query.query_id] = tuple(turns)
        handed_over = (
            list(seen) if chosen is None else [event_id for event_id in chosen if event_id in seen]
        )
        elapsed_seconds = self._clock.monotonic_seconds() - started_seconds
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=event_id,
                    rendered_text=self._rung.text_of(event_id),
                    score=1.0 / rank,
                    rank=rank,
                )
                for rank, event_id in enumerate(handed_over, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=canonical_digest({"arm_id": ARM_ID, "options": self._options})[:12],
        )

    def _answer(self, call: ToolCall, seen: dict[str, None]) -> str:
        if call.tool_name == SEARCH_TOOL:
            return self._search(call.arguments.get("query", ""), seen)
        names = ", ".join(tool.name for tool in TOOLS)
        return f"No tool {call.tool_name!r}. Call one of: {names}, as one JSON object."

    def _search(self, text: str, seen: dict[str, None]) -> str:
        if self._index is None or not text.strip():
            return "No results: the query was empty."
        documents = self._index.search(text, self._results_per_call)
        ranked = event_ranking_from_documents(documents, self._rung.event_ids_by_document)
        found = [scored.event_id for scored in ranked[: self._results_per_call]]
        seen.update(dict.fromkeys(found))
        if not found:
            return "No results."
        return "\n".join(f"[{event_id}] {self._rung.text_of(event_id)}" for event_id in found)


def _whole_number(settings: Mapping[str, ProtocolValue], key: str) -> int:
    value = settings.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidConfigurationError(f"arms.a6_agent.{key} is {value!r}, not a positive count")
    return value


@register_arm(ARM_ID)
def build_agent_bm25_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return AgentBm25Arm(dependencies, options)
