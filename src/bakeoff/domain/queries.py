from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NORMALISED_FIELD_NAMES, TIMESTAMP_FIELD_NAME
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.instants import parse_zoned_instant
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


_SINGLE_VALUE_OPERATORS = (
    ComparisonOperator.EQUALS,
    ComparisonOperator.NOT_EQUALS,
    ComparisonOperator.CONTAINS,
)


@dataclass(frozen=True, slots=True)
class PredicateCondition:
    field_name: str
    operator: ComparisonOperator
    values: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.field_name not in NORMALISED_FIELD_NAMES:
            raise InvalidConfigurationError(
                f"{self.field_name} is not a normalised field; the fields are "
                f"{list(NORMALISED_FIELD_NAMES)}"
            )
        if self.operator is ComparisonOperator.BETWEEN and len(self.values) != 2:
            raise InvalidConfigurationError("a between condition needs exactly two bounds")
        if not self.values:
            raise InvalidConfigurationError(f"condition on {self.field_name} has no value")
        if self.operator in _SINGLE_VALUE_OPERATORS and len(self.values) != 1:
            raise InvalidConfigurationError(
                f"a {self.operator.value} condition takes exactly one value, got {len(self.values)}"
            )
        if self.is_on_timestamp:
            self._require_timestamp_condition()
        elif self.operator is ComparisonOperator.BETWEEN:
            raise InvalidConfigurationError(
                f"between applies to {TIMESTAMP_FIELD_NAME} only, not {self.field_name}"
            )

    @property
    def is_on_timestamp(self) -> bool:
        return self.field_name == TIMESTAMP_FIELD_NAME

    def _require_timestamp_condition(self) -> None:
        if self.operator is ComparisonOperator.CONTAINS:
            raise InvalidConfigurationError("contains does not apply to a timestamp")
        for bound in self.values:
            parse_zoned_instant(bound)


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
        # Gold reads only the evidence its class is defined by, so a leftover of the other kind
        # would be ignored by it yet still pinned as bedrock: refuse it rather than let it mislead.
        if self.query_class is QueryClass.POINT_LOOKUP and self.seed is not None:
            raise InvalidConfigurationError(f"{self.query_id}: a point lookup takes no seed")
        if self.query_class is not QueryClass.POINT_LOOKUP and self.predicate is not None:
            raise InvalidConfigurationError(
                f"{self.query_id}: {self.query_class.value} takes no predicate"
            )
        if not self.text.strip():
            raise InvalidConfigurationError(f"{self.query_id}: query text is empty")

    @property
    def cluster_id(self) -> str:
        """The unit the bootstrap resamples by: a seed and its paraphrases count once."""
        return self.provenance.seed_cluster_id or self.query_id


def digest_of_queries(queries: Iterable[EvaluationQuery]) -> str:
    """One digest for these queries in the order given, each with every field it has.

    Every field rather than the identifier: a query re-authored under the identifier it had asks
    something else and has other gold. The order too, because a mean is summed in it and the
    per-query table is written in it.
    """
    return canonical_digest({"queries": [_digestible(query) for query in queries]})


def _digestible(query: EvaluationQuery) -> dict[str, object]:
    """Every field as plain data, the anchor's instant in the ISO form a digest can read."""
    fields = asdict(query)
    fields["anchor"] = {**fields["anchor"], "timestamp_utc": query.anchor.timestamp_utc.isoformat()}
    return fields
