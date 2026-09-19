from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass


@dataclass(frozen=True, slots=True)
class PointLookupRetrievalMetrics:
    hit_at_k: Mapping[int, float]
    mrr: float


@dataclass(frozen=True, slots=True)
class PrecedentRetrievalMetrics:
    ndcg_at_10: float
    incident_recall_at_10: float


@dataclass(frozen=True, slots=True)
class ChainRetrievalMetrics:
    step_recall_at_k: Mapping[int, float]
    all_steps_found_at_k: Mapping[int, float]


ClassRetrievalMetrics = (
    PointLookupRetrievalMetrics | PrecedentRetrievalMetrics | ChainRetrievalMetrics
)

_RETRIEVAL_METRICS_BY_CLASS: Mapping[QueryClass, type] = {
    QueryClass.POINT_LOOKUP: PointLookupRetrievalMetrics,
    QueryClass.PRECEDENT: PrecedentRetrievalMetrics,
    QueryClass.CHAIN: ChainRetrievalMetrics,
}


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Mode R, computed from the top-100 list with no generator involved."""

    query_class: QueryClass
    recall_at_k: Mapping[int, float]
    per_class: ClassRetrievalMetrics
    null_score_margin: float
    p50_latency_ms: float
    p95_latency_ms: float
    index_build_seconds: float
    index_size_bytes: int

    def __post_init__(self) -> None:
        expected = _RETRIEVAL_METRICS_BY_CLASS[self.query_class]
        if not isinstance(self.per_class, expected):
            raise InvalidConfigurationError(
                f"{self.query_class.value} takes {expected.__name__}, "
                f"got {type(self.per_class).__name__}"
            )


@dataclass(frozen=True, slots=True)
class ChainVerdictMetrics:
    step_recall: float
    order_agreement_tau: float


@dataclass(frozen=True, slots=True)
class VerdictMetrics:
    """Mode E, deterministic. No model judges another model (protocol §4.5)."""

    query_class: QueryClass
    false_negative_rate: float
    false_positive_rate: float
    correct_abstention_rate: float
    wrongful_abstention_rate: float
    answer_set_f1: float
    citation_validity: float
    citation_precision: float
    citation_recall: float
    gated_correctness: float
    input_tokens_per_case: float
    output_tokens_per_case: float
    cost_per_case: float
    p50_latency_ms: float
    p95_latency_ms: float
    chain: ChainVerdictMetrics | None = None

    def __post_init__(self) -> None:
        is_chain = self.query_class is QueryClass.CHAIN
        if is_chain and self.chain is None:
            raise InvalidConfigurationError(
                "CHAIN verdict metrics need step recall and order agreement"
            )
        if not is_chain and self.chain is not None:
            raise InvalidConfigurationError(
                f"{self.query_class.value} has no chain metrics to report"
            )


@dataclass(frozen=True, slots=True)
class ScoringRequest:
    """What both scorers need to turn raw results into measurements, carried as one payload."""

    query_class: QueryClass
    gold_by_query_id: Mapping[str, frozenset[str]]
    null_query_ids: frozenset[str]

    def gold_for(self, query_id: str) -> frozenset[str]:
        return self.gold_by_query_id.get(query_id, frozenset())

    def is_null_query(self, query_id: str) -> bool:
        return query_id in self.null_query_ids
