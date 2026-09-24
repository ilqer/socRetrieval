"""The three gold functions, computed per rung and never stored (ARCHITECTURE section 4).

The rung below is written by hand so every expected value can be read off it:

    run r1 (the seed's run)   a1 09:00:00 T1110   a2 09:00:05 T1078   a3 09:01:00 T1021
    run r2                    b1 10:00:00 T1110   b2 10:00:05 T1078   b3 10:00:07 T1078
                              b4 10:05:00 T1048
    run r3                    c1 11:00:00 T1078
    benign                    n1 09:30:00 alice   n2 09:31:00 bob
"""

from __future__ import annotations

from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.gold import GoldGroup, chain_gold, compute_gold, precedent_gold
from bakeoff.domain.queries import QueryClass, SeedIncident
from event_builders import make_event
from query_builders import equals_predicate, make_query


def attack(event_id: str, clock: str, run_id: str, step_label: str) -> NormalizedEvent:
    return make_event(event_id, clock, run_id=run_id, step_label=step_label)


RUNG = (
    attack("a1", "09:00:00", "r1", "T1110"),
    attack("a2", "09:00:05", "r1", "T1078"),
    attack("a3", "09:01:00", "r1", "T1021"),
    attack("b1", "10:00:00", "r2", "T1110"),
    attack("b2", "10:00:05", "r2", "T1078"),
    attack("b3", "10:00:07", "r2", "T1078"),
    attack("b4", "10:05:00", "r2", "T1048"),
    attack("c1", "11:00:00", "r3", "T1078"),
    make_event("n1", "09:30:00", user="alice"),
    make_event("n2", "09:31:00", user="bob"),
)


def seed(run_id: str, *step_labels: str) -> SeedIncident:
    return SeedIncident(run_id=run_id, event_ids=(), step_labels=step_labels)


# ---- POINT_LOOKUP: the predicate, evaluated over the rung ---------------------------------------


def test_point_lookup_gold_is_every_event_the_predicate_matches() -> None:
    query = make_query("PL-1")  # user_name == alice, the default predicate

    gold = compute_gold(query, RUNG)

    assert gold.event_ids == ("n1",)
    assert not gold.is_null_query


def test_point_lookup_gold_with_no_match_is_a_null_query() -> None:
    query = make_query("PL-2", predicate=equals_predicate("user_name", "nobody"))

    gold = compute_gold(query, RUNG)

    assert gold.event_ids == ()
    assert gold.is_null_query


def test_gold_is_recomputed_from_the_rung_it_is_given() -> None:
    query = make_query("PL-3", predicate=equals_predicate("user_name", "bob"))
    smaller_rung = tuple(event for event in RUNG if event.event_id != "n2")

    assert compute_gold(query, RUNG).event_ids == ("n2",)
    assert compute_gold(query, smaller_rung).event_ids == ()


def test_gold_lists_events_in_time_order_whatever_order_the_rung_arrives_in() -> None:
    query = make_query("PL-4", predicate=equals_predicate("source_system", "auth"))

    forwards = compute_gold(query, RUNG).event_ids
    backwards = compute_gold(query, tuple(reversed(RUNG))).event_ids

    assert forwards == backwards == (
        "a1", "a2", "a3", "n1", "n2", "b1", "b2", "b3", "b4", "c1"
    )  # fmt: skip


# ---- PRECEDENT: matching steps in other runs, never the seed's own ------------------------------


def test_precedent_gold_is_the_matching_steps_of_every_other_run() -> None:
    gold = precedent_gold(seed("r1", "T1078"), RUNG)

    assert gold.event_ids == ("b2", "b3", "c1")


def test_precedent_gold_groups_events_into_incidents_by_run_and_step() -> None:
    gold = precedent_gold(seed("r1", "T1110", "T1078"), RUNG)

    assert gold.event_ids == ("b1", "b2", "b3", "c1")
    assert gold.groups == (
        GoldGroup("r2/T1110", ("b1",)),
        GoldGroup("r2/T1078", ("b2", "b3")),
        GoldGroup("r3/T1078", ("c1",)),
    )


def test_precedent_never_counts_the_seed_run_even_where_its_steps_match() -> None:
    """PrecedentExcludesSeedRun: same-run near-duplicates are not precedent."""
    gold = precedent_gold(seed("r2", "T1078"), RUNG)

    assert gold.event_ids == ("a2", "c1")
    assert not {"b2", "b3"} & set(gold.event_ids)


def test_precedent_with_no_other_run_holding_the_step_is_null() -> None:
    assert precedent_gold(seed("r1", "T1021"), RUNG).is_null_query


def test_benign_events_are_never_precedent() -> None:
    assert not {"n1", "n2"} & set(precedent_gold(seed("r1", "T1110", "T1078"), RUNG).event_ids)


# ---- CHAIN: the labelled steps of the seed's run, in order --------------------------------------


def test_chain_gold_is_the_seed_runs_labelled_events_in_time_order() -> None:
    gold = chain_gold(seed("r2"), RUNG)

    assert gold.event_ids == ("b1", "b2", "b3", "b4")


def test_chain_gold_groups_events_into_steps_in_order_of_first_appearance() -> None:
    shuffled = (RUNG[6], RUNG[4], RUNG[3], RUNG[5], *RUNG[:3], *RUNG[7:])

    gold = chain_gold(seed("r2"), shuffled)

    assert gold.groups == (
        GoldGroup("T1110", ("b1",)),
        GoldGroup("T1078", ("b2", "b3")),
        GoldGroup("T1048", ("b4",)),
    )


def test_chain_gold_is_only_what_the_rung_holds() -> None:
    """Subsampling changes which events exist, so a chain shrinks with the rung."""
    without_last_steps = tuple(event for event in RUNG if event.event_id not in {"b3", "b4"})

    gold = chain_gold(seed("r2"), without_last_steps)

    assert gold.event_ids == ("b1", "b2")
    assert [group.group_id for group in gold.groups] == ["T1110", "T1078"]


def test_chain_of_a_run_the_rung_does_not_hold_is_null() -> None:
    assert chain_gold(seed("r9"), RUNG).is_null_query


def test_events_with_the_same_timestamp_are_ordered_by_identifier() -> None:
    tied = (attack("z9", "09:00:00", "r1", "T1"), attack("a9", "09:00:00", "r1", "T1"))

    assert chain_gold(seed("r1"), tied).event_ids == ("a9", "z9")


# ---- the order that covers every group first ----------------------------------------------------


def test_coverage_order_takes_every_steps_earliest_event_before_any_second() -> None:
    """r2's chain is T1110 (b1), T1078 (b2, b3), T1048 (b4): cut at three, it holds all three."""
    gold = chain_gold(seed("r2"), RUNG)

    assert gold.event_ids_in_coverage_order() == ("b1", "b2", "b4", "b3")


def test_coverage_order_takes_every_incidents_earliest_event_before_any_second() -> None:
    gold = precedent_gold(seed("r1", "T1078"), RUNG)  # r2/T1078 (b2, b3), r3/T1078 (c1)

    assert gold.event_ids_in_coverage_order() == ("b2", "c1", "b3")


def test_coverage_order_of_gold_with_no_groups_is_its_time_order() -> None:
    """A point lookup has no groups: every event is its own finding, and time order stands."""
    gold = compute_gold(make_query("PL-9", predicate=equals_predicate("user_name", "bob")), RUNG)

    assert gold.event_ids_in_coverage_order() == gold.event_ids == ("n2",)


# ---- the dispatcher routes by class -------------------------------------------------------------


def test_compute_gold_routes_each_class_to_its_own_function() -> None:
    precedent = make_query("PR-1", QueryClass.PRECEDENT, seed=seed("r1", "T1078"))
    chain = make_query("CH-1", QueryClass.CHAIN, seed=seed("r2"))

    assert compute_gold(precedent, RUNG).event_ids == ("b2", "b3", "c1")
    assert compute_gold(chain, RUNG).event_ids == ("b1", "b2", "b3", "b4")
