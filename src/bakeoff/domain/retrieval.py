from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from bakeoff.domain.agents import NO_MODEL_COST, AgentLoopLog, ModelCost
from bakeoff.domain.errors import InvalidConfigurationError


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """What an index holds. A document covers one event or many, depending on the chunk unit."""

    document_id: str
    text: str


@dataclass(frozen=True, slots=True)
class ScoredDocument:
    """What an index returns: documents, not events. The arm expands these into events."""

    document_id: str
    score: float


@dataclass(frozen=True, slots=True)
class ScoredEventId:
    event_id: str
    score: float


@dataclass(frozen=True, slots=True)
class IndexStatistics:
    document_count: int
    build_seconds: float
    size_bytes: int


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    event_id: str
    rendered_text: str
    score: float
    rank: int

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise InvalidConfigurationError(f"{self.event_id}: ranks start at 1, got {self.rank}")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query_id: str
    arm_id: str
    evidence: tuple[RetrievedEvidence, ...]
    retrieval_latency_ms: float
    config_hash: str
    agent_loop_log: AgentLoopLog | None = None
    """How an agent arm's loop chose this evidence, call by call (A5, A6); None for every arm
    that runs no loop."""

    def __post_init__(self) -> None:
        expected_ranks = tuple(range(1, len(self.evidence) + 1))
        actual_ranks = tuple(item.rank for item in self.evidence)
        if actual_ranks != expected_ranks:
            raise InvalidConfigurationError(
                f"{self.query_id}: evidence ranks must be 1..n in order, got {actual_ranks}"
            )
        log = self.agent_loop_log
        if log is not None and (log.query_id, log.handed_over_event_ids) != (
            self.query_id,
            self.ranked_event_ids,
        ):
            raise InvalidConfigurationError(
                f"{self.query_id}: the agent loop's log names another query or another hand-over "
                "than this evidence; a run would keep the log of a loop that chose something else"
            )

    @property
    def ranked_event_ids(self) -> tuple[str, ...]:
        return tuple(item.event_id for item in self.evidence)

    @property
    def agent_loop_cost(self) -> ModelCost:
        """What asking the served model cost while this evidence was chosen: an agent loop's
        calls, and nothing for an arm that runs none."""
        return NO_MODEL_COST if self.agent_loop_log is None else self.agent_loop_log.model_cost

    def truncated_to(self, depth: int) -> RetrievalResult:
        return RetrievalResult(
            query_id=self.query_id,
            arm_id=self.arm_id,
            evidence=self.evidence[:depth],
            retrieval_latency_ms=self.retrieval_latency_ms,
            config_hash=self.config_hash,
        )


def event_ranking_from_documents(
    scored_documents: Sequence[ScoredDocument],
    event_ids_by_document: Mapping[str, tuple[str, ...]],
) -> tuple[ScoredEventId, ...]:
    """Expands a ranked list of documents into a ranked list of events.

    Gold is event identifiers, so a chunk that covers many events has to name them all. Each event
    inherits its document's score, and an event two documents reach keeps its better rank: dropping
    the later copy after the cut to depth would let a duplicate push a real answer off the list.
    """
    ranked: list[ScoredEventId] = []
    already_ranked: set[str] = set()
    for document in scored_documents:
        for event_id in event_ids_by_document.get(document.document_id, ()):
            if event_id in already_ranked:
                continue
            already_ranked.add(event_id)
            ranked.append(ScoredEventId(event_id=event_id, score=document.score))
    return tuple(ranked)
