from __future__ import annotations

from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    event_id: str
    rendered_text: str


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

    def __post_init__(self) -> None:
        expected_ranks = tuple(range(1, len(self.evidence) + 1))
        actual_ranks = tuple(item.rank for item in self.evidence)
        if actual_ranks != expected_ranks:
            raise InvalidConfigurationError(
                f"{self.query_id}: evidence ranks must be 1..n in order, got {actual_ranks}"
            )

    @property
    def ranked_event_ids(self) -> tuple[str, ...]:
        return tuple(item.event_id for item in self.evidence)

    def truncated_to(self, depth: int) -> RetrievalResult:
        return RetrievalResult(
            query_id=self.query_id,
            arm_id=self.arm_id,
            evidence=self.evidence[:depth],
            retrieval_latency_ms=self.retrieval_latency_ms,
            config_hash=self.config_hash,
        )
