"""Hand-built queries for tests that exercise one rule at a time."""

from __future__ import annotations

from bakeoff.domain.queries import (
    ComparisonOperator,
    EvaluationQuery,
    ExpectedOutcome,
    FieldPredicate,
    PredicateCombinator,
    PredicateCondition,
    QueryAnchor,
    QueryClass,
    QueryProvenance,
    SeedIncident,
)
from bakeoff.domain.verdicts import VerdictClassification
from event_builders import at


def equals_predicate(field_name: str, value: str) -> FieldPredicate:
    return FieldPredicate(
        PredicateCombinator.ALL,
        (PredicateCondition(field_name, ComparisonOperator.EQUALS, (value,)),),
    )


def make_query(
    query_id: str,
    query_class: QueryClass = QueryClass.POINT_LOOKUP,
    *,
    corpus_id: str = "fixture",
    minimum_rung: int = 12,
    anchor_event_id: str = "e1",
    anchor_clock: str = "09:00:00",
    predicate: FieldPredicate | None = None,
    seed: SeedIncident | None = None,
    should_abstain: bool = False,
    classification: VerdictClassification = VerdictClassification.MALICIOUS,
    answer_set: tuple[str, ...] = (),
    hard_negative_ids: tuple[str, ...] = (),
    paraphrase_of: str | None = None,
) -> EvaluationQuery:
    if query_class is QueryClass.POINT_LOOKUP and predicate is None:
        predicate = equals_predicate("user_name", "alice")
    if query_class is not QueryClass.POINT_LOOKUP and seed is None:
        seed = SeedIncident(run_id="r1", event_ids=(anchor_event_id,), step_labels=("T1",))
    return EvaluationQuery(
        query_id=query_id,
        query_class=query_class,
        corpus_id=corpus_id,
        minimum_rung=minimum_rung,
        text=f"question {query_id}",
        anchor=QueryAnchor(anchor_event_id, at(anchor_clock)),
        expected=ExpectedOutcome(classification, answer_set, should_abstain),
        provenance=QueryProvenance("human", paraphrase_of, None),
        hard_negative_ids=hard_negative_ids,
        predicate=predicate,
        seed=seed,
    )
