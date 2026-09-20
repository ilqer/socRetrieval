"""A query's bedrock is what must exist wherever the query is used: its anchor, its seed events
and its hard negatives. Pinning it into the sampling units is how it reaches the smallest rung."""

from __future__ import annotations

import pytest

from bakeoff.domain.bedrock import (
    BedrockRequirement,
    bedrock_digest,
    bedrock_event_ids,
    bedrock_requirements,
    pin_bedrock_units,
    shares_an_entity,
)
from bakeoff.domain.errors import BedrockMissingAtMinimumRungError
from bakeoff.domain.queries import QueryClass, SeedIncident
from bakeoff.domain.subsampling import SamplingUnit, UnitKind
from event_builders import make_event
from query_builders import make_query


def benign(unit_id: str, *event_ids: str) -> SamplingUnit:
    return SamplingUnit(unit_id, UnitKind.BENIGN_SESSION, event_ids)


def attack(unit_id: str, *event_ids: str) -> SamplingUnit:
    return SamplingUnit(unit_id, UnitKind.LABELLED_ATTACK_STEP, event_ids)


def test_bedrock_is_the_anchor_then_the_seed_events_then_the_hard_negatives() -> None:
    query = make_query(
        "CH-1",
        QueryClass.CHAIN,
        anchor_event_id="a1",
        seed=SeedIncident("r1", ("a1", "a2", "a3"), ("T1", "T2")),
        hard_negative_ids=("n1", "a2", "n2"),
    )

    assert bedrock_event_ids(query) == ("a1", "a2", "a3", "n1", "n2")


def test_a_point_lookup_has_no_seed_so_its_bedrock_is_anchor_and_hard_negatives() -> None:
    query = make_query("PL-1", anchor_event_id="e1", hard_negative_ids=("n1", "n2"))

    assert bedrock_event_ids(query) == ("e1", "n1", "n2")


def test_an_event_needed_by_two_queries_is_required_from_the_smaller_rung() -> None:
    small = make_query("PL-1", minimum_rung=1000, anchor_event_id="e1", hard_negative_ids=("n1",))
    large = make_query("PL-2", minimum_rung=10000, anchor_event_id="e2", hard_negative_ids=("n1",))

    requirements = bedrock_requirements([large, small])

    assert requirements == (
        BedrockRequirement("e1", 1000),
        BedrockRequirement("e2", 10000),
        BedrockRequirement("n1", 1000),
    )


def test_pinning_maps_each_event_to_its_unit_at_the_smallest_rung_that_needs_it() -> None:
    units = [
        attack("r1/T1", "a1", "a2"),
        benign("session-x", "n1", "n2"),
        benign("session-y", "n3"),
    ]
    requirements = (
        BedrockRequirement("a1", 10000),
        BedrockRequirement("n1", 1000),
        BedrockRequirement("n2", 10000),
    )

    pinned = pin_bedrock_units(units, requirements)

    assert pinned == {"r1/T1": 10000, "session-x": 1000}


def test_bedrock_naming_an_event_the_corpus_lacks_is_an_error_not_a_silent_skip() -> None:
    with pytest.raises(BedrockMissingAtMinimumRungError, match="ghost"):
        pin_bedrock_units([benign("session-x", "n1")], (BedrockRequirement("ghost", 1000),))


def test_the_digest_of_the_bedrock_ignores_order_and_changes_with_any_requirement() -> None:
    forwards = (BedrockRequirement("a1", 1000), BedrockRequirement("n1", 10000))

    assert bedrock_digest(forwards) == bedrock_digest(tuple(reversed(forwards)))
    assert bedrock_digest(forwards) != bedrock_digest((BedrockRequirement("a1", 1000),))
    assert bedrock_digest(forwards) != bedrock_digest(
        (BedrockRequirement("a1", 10000), BedrockRequirement("n1", 10000))
    )


def test_no_bedrock_has_no_digest_so_an_unpinned_build_keeps_its_identity() -> None:
    assert bedrock_digest(()) == ""


def test_events_share_an_entity_when_any_named_value_matches() -> None:
    anchor = make_event("e1", user="alice", process="sshd", source_ip="10.0.0.1", host="h1")

    assert shares_an_entity(make_event("e2", user="alice", host="h2"), anchor)
    assert shares_an_entity(make_event("e3", process="sshd", host="h2"), anchor)
    assert shares_an_entity(make_event("e4", source_ip="10.0.0.1", host="h2"), anchor)
    assert shares_an_entity(make_event("e5", host="h1"), anchor)
    assert not shares_an_entity(make_event("e6", user="bob", process="cron", host="h2"), anchor)


def test_two_absent_values_are_not_a_shared_entity() -> None:
    """Both events have no user and no address; an empty string names nothing."""
    assert not shares_an_entity(make_event("e1", host="h1"), make_event("e2", host="h2"))


def test_events_from_the_same_template_share_an_entity() -> None:
    first = make_event("e1", host="h1", template_id="t-login")
    second = make_event("e2", host="h2", template_id="t-login")
    other = make_event("e3", host="h2", template_id="t-sudo")

    assert shares_an_entity(second, first)
    assert not shares_an_entity(other, first)
