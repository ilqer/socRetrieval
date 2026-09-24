"""A6: an agent model searching the lexical index, one call at a time (BUILD-PLAN phase 6).

Frozen at `arms.a6_agent`: the first call is forced to `bm25_search(raw_question)`, each search
returns `results_per_call` events, the agent has `call_budget` calls, and every output goes back
into its context. Agent + BM25 scored 69.4 against a file-browsing agent's 36.9, and a raw agent
exhausted an 80-call budget on 31% of questions at full scale [2607.26497].

The index is A1's: the same rendered rung under the protocol's profile, so A6 against A1 measures
the loop, not a different index. What A6 hands over is what its `finish` call names, in that
order, and only events it was actually shown; naming an event it never saw is not retrieving it,
and each such id is counted rather than dropped in silence. An agent that spends the whole budget
hands over the events it saw, in the order it saw them, cut to the depth asked for.

Every output stays in the conversation, so nothing in it is unbounded: each event a search shows
is cut to `evidence.per_event_token_cap` of the generator's tokens, as the verdict prompt cuts it,
and the loop stops, as if the budget had run out, before a call would not fit the model's window.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import AgentModel, LexicalIndex, Retriever, TokenCounter
from bakeoff.domain.agents import (
    AGENT_PROMPT_ID,
    FINISH_TOOL,
    AgentTranscript,
    AgentTurn,
    ToolCall,
    ToolSpecification,
    count_conversation_tokens,
    event_ids_named_in,
    finish_tool,
    require_agent_prompt,
    require_conversation_token_limit,
    require_positive_count,
)
from bakeoff.domain.chunking import ChunkingOptions
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.prompts import cap_text_to_tokens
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
_SETTINGS_PATH = "arms.a6_agent"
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
"""Part of what the agent is shown: a change of wording here is a new `AGENT_PROMPT_ID`."""


class AgentBm25Arm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        protocol = dependencies.protocol
        settings = protocol.require_mapping(_SETTINGS_PATH)
        for key, implemented in _IMPLEMENTED.items():
            if settings.get(key) != implemented:
                raise InvalidConfigurationError(
                    f"{_SETTINGS_PATH}.{key} is {settings.get(key)!r}; this arm implements "
                    f"{implemented}"
                )
        require_agent_prompt(ARM_ID, options)
        self._results_per_call = require_positive_count(
            settings, _SETTINGS_PATH, "results_per_call"
        )
        self._call_budget = require_positive_count(settings, _SETTINGS_PATH, "call_budget")
        self._per_event_token_cap = protocol.require_integer("evidence.per_event_token_cap")
        self._conversation_token_limit = require_conversation_token_limit(
            ARM_ID, options, protocol.require_integer("generator.max_output_tokens")
        )
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._new_lexical_index = dependencies.new_lexical_index
        self._token_counter: TokenCounter = dependencies.new_token_counter(options)
        self._agent: AgentModel = dependencies.new_agent_model(options)
        self._options = dict(options)
        self._configuration_digest = canonical_digest(
            {"arm_id": ARM_ID, "agent_prompt": AGENT_PROMPT_ID, "options": self._options}
        )[:12]
        self._render_profile = RenderProfile.from_protocol(protocol)
        self._chunking = ChunkingOptions.from_protocol(protocol)
        self._rung = RenderedRung.of((), self._render_profile, self._chunking)
        self._index: LexicalIndex | None = None
        self.turns_by_query_id: dict[str, tuple[AgentTurn, ...]] = {}
        """Every call and output per query, kept so a run can log what the agent did."""
        self.never_shown_id_count_by_query_id: dict[str, int] = {}
        """How many ids each query's `finish` named that the agent was never shown. They are not
        handed over, and counted so that an agent copying ids wrongly shows as that, rather than
        as an arm that found nothing."""
        self.has_run_out_of_window_by_query_id: dict[str, bool] = {}
        """Whether each query's loop stopped because its next call would not fit the model's
        window, handing over as if the budget had run out. How often is the count of True."""

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        events = tuple(self._event_store.read(corpus_slice))
        self._rung = RenderedRung.of(events, self._render_profile, self._chunking)
        self._index = self._new_lexical_index(self._options)
        return self._index.build(self._rung.indexed_documents())

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        """What `finish` names is handed over whole: the agent chose it, so `depth` is not A6's to
        cut (protocol 4.1). What it saw without finishing is cut to `depth`, because nobody chose
        it, and whole it would be every event of up to `call_budget` searches."""
        if self._index is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is nothing to search")
        started_seconds = self._clock.monotonic_seconds()
        # The whole conversation is sent again before every call; counting each text once per
        # query keeps a long loop from tokenising its first output once for every call after it.
        count_tokens = functools.cache(self._token_counter.count)
        seen: dict[str, None] = {}
        first = ToolCall(SEARCH_TOOL, {"query": query.text})
        turns = [AgentTurn(first, self._search(query.text, seen, count_tokens))]
        chosen: tuple[str, ...] | None = None
        has_run_out_of_window = False
        while len(turns) < self._call_budget:
            transcript = AgentTranscript(
                query.text, TOOLS, tuple(turns), self._call_budget - len(turns)
            )
            if count_conversation_tokens(transcript, count_tokens) > self._conversation_token_limit:
                has_run_out_of_window = True
                break
            call = self._agent.next_call(transcript)
            if call.tool_name == FINISH_TOOL:
                chosen = event_ids_named_in(call.arguments.get("event_ids", ""))
                break
            turns.append(AgentTurn(call, self._answer(call, seen, count_tokens)))
        self.turns_by_query_id[query.query_id] = tuple(turns)
        self.has_run_out_of_window_by_query_id[query.query_id] = has_run_out_of_window
        if chosen is None:
            handed_over = list(seen)[:depth]
        else:
            handed_over = [event_id for event_id in chosen if event_id in seen]
        self.never_shown_id_count_by_query_id[query.query_id] = (
            0 if chosen is None else len(chosen) - len(handed_over)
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
            config_hash=self._configuration_digest,
        )

    def _answer(
        self, call: ToolCall, seen: dict[str, None], count_tokens: Callable[[str], int]
    ) -> str:
        if call.tool_name == SEARCH_TOOL:
            return self._search(call.arguments.get("query", ""), seen, count_tokens)
        names = ", ".join(tool.name for tool in TOOLS)
        return f"No tool {call.tool_name!r}. Call one of: {names}, as one JSON object."

    def _search(self, text: str, seen: dict[str, None], count_tokens: Callable[[str], int]) -> str:
        if self._index is None or not text.strip():
            return "No results: the query was empty."
        documents = self._index.search(text, self._results_per_call)
        ranked = event_ranking_from_documents(documents, self._rung.event_ids_by_document)
        found = [scored.event_id for scored in ranked[: self._results_per_call]]
        seen.update(dict.fromkeys(found))
        if not found:
            return "No results."
        return "\n".join(
            f"[{event_id}] "
            + cap_text_to_tokens(
                self._rung.text_of(event_id), self._per_event_token_cap, count_tokens
            )
            for event_id in found
        )


@register_arm(ARM_ID)
def build_agent_bm25_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return AgentBm25Arm(dependencies, options)
