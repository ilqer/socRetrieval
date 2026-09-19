from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.verdicts import VerdictClassification


class QueryClass(Enum):
    POINT_LOOKUP = "POINT_LOOKUP"
    PRECEDENT = "PRECEDENT"
    CHAIN = "CHAIN"


class PredicateCombinator(Enum):
    ALL = "all"
    ANY = "any"


class ComparisonOperator(Enum):
    EQUALS = "eq"
    NOT_EQUALS = "ne"
    CONTAINS = "contains"
    BETWEEN = "between"
    IS_ONE_OF = "in"


@dataclass(frozen=True, slots=True)
class PredicateCondition:
    field_name: str
    operator: ComparisonOperator
    values: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.operator is ComparisonOperator.BETWEEN and len(self.values) != 2:
            raise InvalidConfigurationError("a between condition needs exactly two bounds")
        if not self.values:
            raise InvalidConfigurationError(f"condition on {self.field_name} has no value")


@dataclass(frozen=True, slots=True)
class FieldPredicate:
    combinator: PredicateCombinator
    conditions: tuple[PredicateCondition, ...]

    def __post_init__(self) -> None:
        if not self.conditions:
            raise InvalidConfigurationError("a predicate needs at least one condition")


@dataclass(frozen=True, slots=True)
class QueryAnchor:
    event_id: str
    timestamp_utc: datetime


@dataclass(frozen=True, slots=True)
class SeedIncident:
    run_id: str
    event_ids: tuple[str, ...]
    step_labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExpectedOutcome:
    classification: VerdictClassification
    answer_set: tuple[str, ...]
    should_abstain: bool


@dataclass(frozen=True, slots=True)
class QueryProvenance:
    author: str
    paraphrase_of: str | None
    second_annotator: str | None

    @property
    def is_paraphrase(self) -> bool:
        return self.paraphrase_of is not None

    @property
    def seed_cluster_id(self) -> str | None:
        """Paraphrases resample with their seed, so they share its cluster (protocol §4.4)."""
        return self.paraphrase_of


@dataclass(frozen=True, slots=True)
class EvaluationQuery:
    query_id: str
    query_class: QueryClass
    corpus_id: str
    minimum_rung: int
    text: str
    anchor: QueryAnchor
    expected: ExpectedOutcome
    provenance: QueryProvenance
    hard_negative_ids: tuple[str, ...]
    predicate: FieldPredicate | None = None
    seed: SeedIncident | None = None

    def __post_init__(self) -> None:
        if self.query_class is QueryClass.POINT_LOOKUP and self.predicate is None:
            raise InvalidConfigurationError(f"{self.query_id}: a point lookup needs a predicate")
        if self.query_class is not QueryClass.POINT_LOOKUP and self.seed is None:
            raise InvalidConfigurationError(
                f"{self.query_id}: {self.query_class.value} needs a seed"
            )
        if not self.text.strip():
            raise InvalidConfigurationError(f"{self.query_id}: query text is empty")

    @property
    def cluster_id(self) -> str:
        """The unit the bootstrap resamples by: a seed and its paraphrases count once."""
        return self.provenance.seed_cluster_id or self.query_id
