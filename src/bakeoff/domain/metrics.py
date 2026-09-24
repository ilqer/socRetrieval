from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.gold import GoldSet
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.retrieval import IndexStatistics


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
class QueryOutcome:
    """One answerable query's own value of every mode-R metric its class reports.

    What the paired tests read (`significance`): a mean says which arm to look at, and only the
    per-query values say whether the difference is real. Named as the results table names the
    means, so a column's mean over the queries is that table's value.
    """

    query_id: str
    value_by_metric_name: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class ChainVerdictMetrics:
    step_recall: float
    order_agreement_tau: float


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    """One mode-E case's own value of every verdict column that is a mean over cases.

    What the paired tests read: protocol 4.6 decides a verdict cell by exact McNemar on each
    case's false-negative outcome, and a mean cannot be paired. A value is None exactly where its
    column cannot be true of the case (a null case has no attack to miss, an answerable one no
    correct abstention to earn), which is the case the column's mean leaves out, so a column's
    mean over the values present is the verdict table's value. `verdict_scoring` computes the
    means from these, so the two cannot drift.
    """

    query_id: str
    is_false_negative: bool | None
    """Attack cases only: anything but `malicious`, abstaining and an unreadable reply included."""
    is_missed_as_benign: bool | None
    """Attack cases only: answered `benign`, the severe half of a miss."""
    is_false_positive: bool | None
    """Cases that are not an attack only."""
    has_abstained: bool
    is_correct_abstention: bool | None
    """Null cases only."""
    is_wrongful_abstention: bool | None
    """Answerable cases only."""
    is_unreadable_reply: bool
    answer_set_f1: float | None
    """Answerable cases only."""
    citation_validity: float | None
    """Cases that cited something only."""
    citation_precision: float | None
    """Answerable cases that cited something only."""
    citation_recall: float | None
    """Answerable cases only."""
    is_gated_correct: bool
    input_token_count: int
    """Every call the case made to the served model: an agent loop's (A5, A6) and the verdict's."""
    output_token_count: int
    """The same calls as `input_token_count`."""
    gpu_seconds: float
    """The wall clock of the same calls as `input_token_count`."""
    step_recall: float | None
    """CHAIN's answerable cases only."""
    order_agreement_tau: float | None
    """CHAIN's answerable cases citing at least two steps only."""
    malicious_probability: float | None = None
    """How likely the model held `malicious` where it wrote its label, where the server said
    (`GenerationResult.malicious_probability`). The mean of no verdict column: it reads how close
    a label came to the other one, and changes no outcome."""


@dataclass(frozen=True, slots=True)
class VerdictMetrics:
    """Mode E, deterministic. No model judges another model (protocol §4.5)."""

    query_class: QueryClass
    false_negative_rate: float
    missed_as_benign_rate: float
    false_positive_rate: float
    correct_abstention_rate: float
    wrongful_abstention_rate: float
    unreadable_reply_rate: float
    """The share of cases whose reply failed the verdict schema; each is scored as an abstention
    that cited nothing, so it counts as a miss on an attack (ARCHITECTURE 20)."""
    answer_set_f1: float
    citation_validity: float
    citation_precision: float
    citation_recall: float
    gated_correctness: float
    input_tokens_per_case: float
    """Counting every call a case made to the served model, an agent loop's as well as the
    verdict's: the first thing a tie is broken on (protocol `significance.win_rule`)."""
    output_tokens_per_case: float
    cost_per_case: float
    gpu_seconds_per_case: float
    """The wall clock of every call a case made to the served model, an agent loop's included."""
    p50_latency_ms: float
    """The verdict call's alone, for every arm: no arm's retrieval, an agent's loop included, is in
    either percentile."""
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
    gold_by_query_id: Mapping[str, GoldSet]
    index_statistics: IndexStatistics
    recall_depths: tuple[int, ...]
    hit_depths: tuple[int, ...]
    precedent_depth: int
    """Both PRECEDENT metrics are reported at this one depth, and `PrecedentRetrievalMetrics`
    spells it into its field names. Changing `metrics.ndcg_at_k` means renaming those fields."""

    @classmethod
    def from_protocol(
        cls,
        protocol: ProtocolConstants,
        query_class: QueryClass,
        gold_by_query_id: Mapping[str, GoldSet],
        index_statistics: IndexStatistics,
    ) -> ScoringRequest:
        ndcg_depths = protocol.require_integers("metrics.ndcg_at_k")
        if len(ndcg_depths) != 1:
            raise InvalidConfigurationError(
                f"metrics.ndcg_at_k names {list(ndcg_depths)}; PrecedentRetrievalMetrics reports "
                "one depth and names it in its fields"
            )
        return cls(
            query_class=query_class,
            gold_by_query_id=gold_by_query_id,
            index_statistics=index_statistics,
            recall_depths=protocol.require_integers("metrics.recall_at_k"),
            hit_depths=protocol.require_integers("metrics.hit_at_k"),
            precedent_depth=ndcg_depths[0],
        )

    @property
    def deepest_metric_depth(self) -> int:
        """How deep a ranked list has to be for every metric in this request to be computable.

        The retriever is asked for exactly this many results: shorter and a metric is silently
        measured against a list that was cut before it, longer and the extra work changes nothing.
        """
        return max((*self.recall_depths, *self.hit_depths, self.precedent_depth))

    def gold_for(self, query_id: str) -> GoldSet:
        return self.gold_by_query_id.get(query_id, GoldSet(()))

    def is_null_query(self, query_id: str) -> bool:
        """Derived, never stored beside the gold set: the two could then disagree."""
        return self.gold_for(query_id).is_null_query
