"""The three subsampling rules each break silently, so each has its own failing test first.

The synthetic corpus is sized so the expected numbers can be checked by hand:

    100 benign sessions x 5 events  = 500 benign events
     10 attack steps    x 2 events  =  20 attack events
    native event-level anomaly ratio = 20 / 520 = 1 / 26

so a rung of 104 events holds 4 attack events, 260 holds 10, and 520 holds all 20.
"""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import (
    InvalidConfigurationError,
    RungNestingViolationError,
    RungUnreachableError,
)
from bakeoff.domain.subsampling import (
    RungSelection,
    SamplingUnit,
    UnitKind,
    check_rungs_are_nested,
    subsample_preserving_anomaly_ratio,
)

SEED = 20260918
RUNGS = (104, 260, 520)


def benign_units(count: int = 100, events_each: int = 5) -> list[SamplingUnit]:
    return [
        SamplingUnit(
            unit_id=f"session-{index:03d}",
            kind=UnitKind.BENIGN_SESSION,
            event_ids=tuple(f"b{index:03d}-{position}" for position in range(events_each)),
        )
        for index in range(count)
    ]


def attack_units(count: int = 10, events_each: int = 2) -> list[SamplingUnit]:
    return [
        SamplingUnit(
            unit_id=f"step-{index:02d}",
            kind=UnitKind.LABELLED_ATTACK_STEP,
            event_ids=tuple(f"a{index:02d}-{position}" for position in range(events_each)),
        )
        for index in range(count)
    ]


def corpus() -> list[SamplingUnit]:
    return benign_units() + attack_units()


def by_size(selections: tuple[RungSelection, ...]) -> dict[int, RungSelection]:
    return {selection.rung_size: selection for selection in selections}


# --- rule 3: strict nesting -------------------------------------------------------------------


def test_each_rung_is_a_subset_of_the_next_larger_one() -> None:
    rungs = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED))

    assert set(rungs[104].event_ids) < set(rungs[260].event_ids) < set(rungs[520].event_ids)


@pytest.mark.parametrize("seed", [1, 2, 3, 20260918, 99999])
def test_nesting_holds_for_every_seed_not_just_the_frozen_one(seed: int) -> None:
    selections = subsample_preserving_anomaly_ratio(corpus(), RUNGS, seed)

    check_rungs_are_nested(selections)


@pytest.mark.parametrize("seed", range(20))
def test_nesting_survives_units_of_uneven_size(seed: int) -> None:
    """A fill that skipped an oversized unit and carried on would break nesting for some draws."""
    sizes = [1, 7, 2, 9, 3, 4, 1, 6, 2, 5, 8, 3]
    attacks = [
        SamplingUnit(
            f"step-{i}", UnitKind.LABELLED_ATTACK_STEP, tuple(f"a{i}-{n}" for n in range(size))
        )
        for i, size in enumerate(sizes)
    ]
    benign = [
        SamplingUnit(
            f"session-{i}", UnitKind.BENIGN_SESSION, tuple(f"b{i}-{n}" for n in range(1 + i % 9))
        )
        for i in range(300)
    ]

    selections = subsample_preserving_anomaly_ratio(attacks + benign, (150, 400, 900), seed)

    check_rungs_are_nested(selections)


def test_the_nesting_check_rejects_a_smaller_rung_with_an_event_the_larger_one_lacks() -> None:
    small = RungSelection(
        rung_size=10, unit_ids=("u1",), event_ids=("e1", "e2"), attack_event_count=0
    )
    large = RungSelection(
        rung_size=20, unit_ids=("u2",), event_ids=("e3", "e4"), attack_event_count=0
    )

    with pytest.raises(RungNestingViolationError):
        check_rungs_are_nested((small, large))


# --- rule 2: constant native anomaly ratio ----------------------------------------------------


@pytest.mark.parametrize(("rung_size", "attack_events"), [(104, 4), (260, 10), (520, 20)])
def test_every_rung_carries_the_native_anomaly_ratio(rung_size: int, attack_events: int) -> None:
    rungs = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED))

    assert rungs[rung_size].attack_event_count == attack_events
    assert len(rungs[rung_size].event_ids) == rung_size


def test_the_ratio_is_native_to_the_corpus_not_a_fixed_constant() -> None:
    """Halving the attack volume must halve the attack share of a rung of the same size."""
    sparse = benign_units() + attack_units(count=5)  # 10 attack events in 510: 1 / 51

    rung = by_size(subsample_preserving_anomaly_ratio(sparse, (102,), SEED))[102]

    assert rung.attack_event_count == 2


def test_units_of_uneven_size_land_within_one_unit_of_the_target() -> None:
    uneven_attacks = [
        SamplingUnit(
            f"step-{index}",
            UnitKind.LABELLED_ATTACK_STEP,
            tuple(f"a{index}-{n}" for n in range(size)),
        )
        for index, size in enumerate([1, 3, 2, 5, 1, 4])
    ]
    units = benign_units(count=200) + uneven_attacks  # 16 attack events in 1016
    target = round(16 / 1016 * 500)

    rung = by_size(subsample_preserving_anomaly_ratio(units, (500,), SEED))[500]

    assert rung.attack_event_count <= target
    assert target - rung.attack_event_count < 5  # the largest attack unit


# --- rule 1: whole units only -----------------------------------------------------------------


def test_a_unit_is_either_entirely_in_a_rung_or_entirely_absent() -> None:
    units = corpus()
    rungs = subsample_preserving_anomaly_ratio(units, RUNGS, SEED)

    for rung in rungs:
        present = set(rung.event_ids)
        for unit in units:
            in_rung = [event_id in present for event_id in unit.event_ids]
            assert all(in_rung) or not any(in_rung), unit.unit_id


def test_the_selected_units_account_for_exactly_the_selected_events() -> None:
    units = {unit.unit_id: unit for unit in corpus()}
    rung = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED))[260]

    from_units = {event_id for unit_id in rung.unit_ids for event_id in units[unit_id].event_ids}

    assert from_units == set(rung.event_ids)


# --- determinism and the pinned bedrock -------------------------------------------------------


def test_the_same_seed_gives_the_same_rungs_whatever_order_units_arrive_in() -> None:
    forward = subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED)
    shuffled = subsample_preserving_anomaly_ratio(list(reversed(corpus())), RUNGS, SEED)

    assert forward == shuffled


def test_a_different_seed_draws_a_different_smallest_rung() -> None:
    first = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, 1))[104]
    second = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, 2))[104]

    assert set(first.unit_ids) != set(second.unit_ids)


def test_pinned_units_are_present_at_every_rung_and_count_against_the_budget() -> None:
    pinned = ("step-07", "session-042")

    rungs = subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_unit_ids=pinned)

    for rung in rungs:
        assert set(pinned) <= set(rung.unit_ids)
        assert len(rung.event_ids) == rung.rung_size
    assert by_size(rungs)[104].attack_event_count == 4


def test_pinned_units_that_do_not_fit_the_smallest_rung_are_an_error() -> None:
    every_attack_step = tuple(unit.unit_id for unit in attack_units())

    with pytest.raises(RungUnreachableError):
        subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_unit_ids=every_attack_step)


# --- refusals ---------------------------------------------------------------------------------


def test_a_rung_larger_than_the_corpus_is_unreachable_rather_than_quietly_short() -> None:
    with pytest.raises(RungUnreachableError):
        subsample_preserving_anomaly_ratio(corpus(), (104, 5200), SEED)


def test_rung_sizes_must_be_strictly_ascending() -> None:
    with pytest.raises(InvalidConfigurationError):
        subsample_preserving_anomaly_ratio(corpus(), (260, 104), SEED)


def test_a_pinned_identifier_that_names_no_unit_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError):
        subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_unit_ids=("ghost",))


def test_a_corpus_with_no_attack_events_cannot_state_a_native_ratio() -> None:
    with pytest.raises(InvalidConfigurationError):
        subsample_preserving_anomaly_ratio(benign_units(), (100,), SEED)


def test_a_unit_must_have_events() -> None:
    with pytest.raises(InvalidConfigurationError):
        SamplingUnit("empty", UnitKind.BENIGN_SESSION, ())


# --- bedrock pinned from the smallest rung its query is used at ---------------------------------


def test_bedrock_pinned_from_a_larger_rung_leaves_the_smaller_rung_as_it_was() -> None:
    """A query used only at 260 must not change what the 104 rung holds."""
    unpinned = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED))
    absent_from_104 = [
        unit.unit_id for unit in attack_units() if unit.unit_id not in unpinned[104].unit_ids
    ][:2]
    pinned = dict.fromkeys(absent_from_104, 260)

    rungs = by_size(
        subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_from_rung=pinned)
    )

    assert rungs[104] == unpinned[104]
    assert set(absent_from_104) <= set(rungs[260].unit_ids)
    assert set(absent_from_104) <= set(rungs[520].unit_ids)
    assert set(rungs[104].event_ids) < set(rungs[260].event_ids) < set(rungs[520].event_ids)


def test_a_unit_pinned_from_the_smallest_rung_is_present_at_every_rung() -> None:
    pinned = {"step-07": 104, "session-042": 104}

    rungs = subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_from_rung=pinned)

    for rung in rungs:
        assert set(pinned) <= set(rung.unit_ids)


@pytest.mark.parametrize("pinned_from", [104, 260])
def test_bedrock_too_large_for_the_rung_it_is_pinned_from_is_an_error(pinned_from: int) -> None:
    """Six attack steps are twelve events: more than the 104 rung's four and the 260 rung's ten."""
    six_steps = {f"step-{index:02d}": pinned_from for index in range(6)}

    with pytest.raises(RungUnreachableError, match="pinned"):
        subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_from_rung=six_steps)


def test_a_unit_pinned_from_a_rung_names_a_real_unit() -> None:
    with pytest.raises(InvalidConfigurationError, match="ghost"):
        subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED, pinned_from_rung={"ghost": 104})


def test_bedrock_that_cannot_share_a_rung_with_the_smaller_rungs_draw_is_named_as_such() -> None:
    """Four attack steps are eight events; with the 104 rung's two random steps that is twelve,
    over the 260 rung's ten. The error must say the bedrock does not fit, not that nesting broke."""
    unpinned = by_size(subsample_preserving_anomaly_ratio(corpus(), RUNGS, SEED))
    absent_from_104 = [
        unit.unit_id for unit in attack_units() if unit.unit_id not in unpinned[104].unit_ids
    ][:4]

    with pytest.raises(RungUnreachableError, match="pinned"):
        subsample_preserving_anomaly_ratio(
            corpus(), RUNGS, SEED, pinned_from_rung=dict.fromkeys(absent_from_104, 260)
        )
