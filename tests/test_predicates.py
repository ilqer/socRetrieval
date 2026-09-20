"""The one predicate evaluator, shared by point-lookup gold, the shortcut baselines and the
text-to-query arm's validation. Expected values are worked out by hand from the events below."""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NORMALISED_FIELD_NAMES
from bakeoff.domain.predicates import event_matches, select_matching_events
from bakeoff.domain.queries import (
    ComparisonOperator,
    FieldPredicate,
    PredicateCombinator,
    PredicateCondition,
)
from event_builders import at, make_event

EQ = ComparisonOperator.EQUALS
NE = ComparisonOperator.NOT_EQUALS
CONTAINS = ComparisonOperator.CONTAINS
BETWEEN = ComparisonOperator.BETWEEN
IN = ComparisonOperator.IS_ONE_OF


def condition(field_name: str, operator: ComparisonOperator, *values: str) -> PredicateCondition:
    return PredicateCondition(field_name=field_name, operator=operator, values=values)


def all_of(*conditions: PredicateCondition) -> FieldPredicate:
    return FieldPredicate(PredicateCombinator.ALL, conditions)


def any_of(*conditions: PredicateCondition) -> FieldPredicate:
    return FieldPredicate(PredicateCombinator.ANY, conditions)


LOGIN = make_event(
    "e1", "09:00:00", user="alice", process="sshd", source_ip="10.1.0.15", message="Accepted"
)
FAILURE = make_event(
    "e2",
    "09:00:10",
    user="admin",
    process="sshd",
    source_ip="203.0.113.44",
    message="Failed password",
    severity="warning",
)
SUDO = make_event("e3", "09:01:00", user="alice", process="sudo", template_id="t-sudo")
EVENTS = (LOGIN, FAILURE, SUDO)


def matching_ids(predicate: FieldPredicate) -> list[str]:
    return [event.event_id for event in select_matching_events(predicate, EVENTS)]


def test_equality_on_an_entity_field() -> None:
    assert matching_ids(all_of(condition("user_name", EQ, "alice"))) == ["e1", "e3"]


def test_inequality_keeps_events_whose_field_holds_another_value() -> None:
    assert matching_ids(all_of(condition("process_name", NE, "sshd"))) == ["e3"]


def test_contains_is_a_case_sensitive_substring_match() -> None:
    assert matching_ids(all_of(condition("message", CONTAINS, "password"))) == ["e2"]
    assert matching_ids(all_of(condition("message", CONTAINS, "PASSWORD"))) == []


def test_is_one_of_matches_any_listed_value() -> None:
    assert matching_ids(all_of(condition("user_name", IN, "admin", "alice"))) == ["e1", "e2", "e3"]
    assert matching_ids(all_of(condition("user_name", IN, "bob", "carol"))) == []


def test_between_includes_both_bounds() -> None:
    window = condition("timestamp_utc", BETWEEN, "2026-03-01T09:00:10Z", "2026-03-01T09:01:00Z")

    assert matching_ids(all_of(window)) == ["e2", "e3"]


def test_between_compares_instants_not_text_so_an_offset_bound_is_respected() -> None:
    """12:00:10+03:00 is 09:00:10Z; a text comparison would order it after 09:01."""
    window = condition(
        "timestamp_utc", BETWEEN, "2026-03-01T12:00:10+03:00", "2026-03-01T09:00:59Z"
    )

    assert matching_ids(all_of(window)) == ["e2"]


def test_all_requires_every_condition() -> None:
    predicate = all_of(condition("user_name", EQ, "alice"), condition("process_name", EQ, "sudo"))

    assert matching_ids(predicate) == ["e3"]


def test_any_requires_one_condition() -> None:
    predicate = any_of(condition("user_name", EQ, "admin"), condition("process_name", EQ, "sudo"))

    assert matching_ids(predicate) == ["e2", "e3"]


def test_an_absent_template_reads_as_the_empty_string() -> None:
    assert matching_ids(all_of(condition("template_id", EQ, "t-sudo"))) == ["e3"]
    assert matching_ids(all_of(condition("template_id", NE, "t-sudo"))) == ["e1", "e2"]


def test_event_matches_agrees_with_selection() -> None:
    predicate = all_of(condition("severity", EQ, "warning"))

    assert [event_matches(predicate, event) for event in EVENTS] == [False, True, False]


@pytest.mark.parametrize("field_name", NORMALISED_FIELD_NAMES)
def test_every_normalised_field_can_be_evaluated(field_name: str) -> None:
    """The field list is the single one the normalizer, store and evaluator all read."""
    value = at("09:00:00").isoformat() if field_name == "timestamp_utc" else "x"

    event_matches(all_of(condition(field_name, EQ, value)), LOGIN)


def test_a_field_outside_the_normalised_list_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="dst_port"):
        condition("dst_port", EQ, "22")


def test_a_timestamp_bound_that_is_not_an_instant_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="timestamp"):
        condition("timestamp_utc", BETWEEN, "09:00", "10:00")


def test_a_timestamp_bound_without_a_zone_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="zone"):
        condition("timestamp_utc", EQ, "2026-03-01T09:00:00")


def test_contains_on_a_timestamp_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="contains"):
        condition("timestamp_utc", CONTAINS, "2026-03-01")


def test_between_on_a_text_field_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="between"):
        condition("user_name", BETWEEN, "a", "b")


@pytest.mark.parametrize("operator", [EQ, NE, CONTAINS])
def test_a_single_value_operator_refuses_two_values(operator: ComparisonOperator) -> None:
    with pytest.raises(InvalidConfigurationError, match="exactly one"):
        condition("user_name", operator, "a", "b")
