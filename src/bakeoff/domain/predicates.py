"""The one predicate evaluator.

Point-lookup gold, the shortcut baselines and the text-to-query arm's validation all evaluate a
`FieldPredicate` here, so a disagreement between them can only be a real disagreement.
"""

from __future__ import annotations

from collections.abc import Iterable

from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.instants import parse_zoned_instant
from bakeoff.domain.queries import (
    ComparisonOperator,
    FieldPredicate,
    PredicateCombinator,
    PredicateCondition,
)


def event_matches(predicate: FieldPredicate, event: NormalizedEvent) -> bool:
    """True when the event satisfies the predicate under its combinator."""
    outcomes = (_condition_holds(condition, event) for condition in predicate.conditions)
    if predicate.combinator is PredicateCombinator.ALL:
        return all(outcomes)
    return any(outcomes)


def select_matching_events(
    predicate: FieldPredicate, events: Iterable[NormalizedEvent]
) -> tuple[NormalizedEvent, ...]:
    return tuple(event for event in events if event_matches(predicate, event))


def _condition_holds(condition: PredicateCondition, event: NormalizedEvent) -> bool:
    if condition.is_on_timestamp:
        return _timestamp_condition_holds(condition, event)
    # An absent value is the empty string, which is how the store and the entity fields already
    # spell it, so a missing template identifier is equal to "" and unequal to everything else.
    value = _field_text(event, condition.field_name)
    match condition.operator:
        case ComparisonOperator.EQUALS:
            return value == condition.values[0]
        case ComparisonOperator.NOT_EQUALS:
            return value != condition.values[0]
        case ComparisonOperator.CONTAINS:
            return condition.values[0] in value
        case ComparisonOperator.IS_ONE_OF:
            return value in condition.values
        case ComparisonOperator.BETWEEN:
            raise AssertionError("between on a text field is refused when the condition is built")


def _timestamp_condition_holds(condition: PredicateCondition, event: NormalizedEvent) -> bool:
    instant = event.timestamp_utc
    bounds = [parse_zoned_instant(text) for text in condition.values]
    match condition.operator:
        case ComparisonOperator.EQUALS:
            return instant == bounds[0]
        case ComparisonOperator.NOT_EQUALS:
            return instant != bounds[0]
        case ComparisonOperator.IS_ONE_OF:
            return instant in bounds
        case ComparisonOperator.BETWEEN:
            return bounds[0] <= instant <= bounds[1]
        case ComparisonOperator.CONTAINS:
            raise AssertionError("contains on a timestamp is refused when the condition is built")


def _field_text(event: NormalizedEvent, field_name: str) -> str:
    if hasattr(event.entities, field_name):
        return str(getattr(event.entities, field_name))
    value = getattr(event, field_name)
    return "" if value is None else str(value)
