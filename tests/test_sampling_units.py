"""Sessions and attack steps are the units a rung is drawn from; counts here are worked by hand.

Benign sessions key on (host, process, user) and split after a gap of inactivity. In the fixture
the only gap between 5 and 60 minutes is bob's systemd-logind pair at 09:05:40 and 09:30:12, 24.5
minutes apart: three sessions at a 5 minute split, two at 30 or 60. The next nearest gaps are 62
minutes or more, so a 60 minute split changes nothing further. dave's two sudo lines, three
seconds apart, share one session. That gives 26 benign sessions at 5 minutes and 25 at 30 and 60,
plus the four steps of attack run r1.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.sampling_units import build_sampling_units
from bakeoff.domain.subsampling import UnitKind
from event_builders import make_event

SESSION_KEY = ("host", "process", "user")
CAP = 25
"""The protocol's cap. No fixture unit holds more than three events, so it splits none."""


@pytest.fixture(scope="module")
def events(fixture_root: Path) -> list[NormalizedEvent]:
    return list(FixtureCorpusLoader().load(fixture_root / "corpus"))


def units_of(events: list[NormalizedEvent], kind: UnitKind, split_minutes: int = 5):  # type: ignore[no-untyped-def]
    built = build_sampling_units(events, SESSION_KEY, split_minutes, maximum_unit_events=CAP)
    return [unit for unit in built if unit.kind is kind]


def test_every_event_lands_in_exactly_one_unit(events: list[NormalizedEvent]) -> None:
    built = build_sampling_units(events, SESSION_KEY, 5, maximum_unit_events=CAP)

    placed = [event_id for unit in built for event_id in unit.event_ids]

    assert sorted(placed) == sorted(event.event_id for event in events)


def test_the_attack_run_becomes_one_unit_per_labelled_step(events: list[NormalizedEvent]) -> None:
    steps = units_of(events, UnitKind.LABELLED_ATTACK_STEP)

    sizes = {unit.unit_id: len(unit.event_ids) for unit in steps}

    assert sizes == {"r1/T1110.001": 2, "r1/T1078": 3, "r1/T1021.004": 2, "r1/T1048": 2}


def test_a_step_unit_spans_both_source_files(events: list[NormalizedEvent]) -> None:
    step = next(
        unit
        for unit in units_of(events, UnitKind.LABELLED_ATTACK_STEP)
        if unit.unit_id == "r1/T1078"
    )

    assert sorted(step.event_ids) == ["auth:21", "auth:22", "process:5"]


@pytest.mark.parametrize(("split_minutes", "sessions"), [(5, 26), (30, 25), (60, 25)])
def test_benign_sessions_split_on_inactivity(
    events: list[NormalizedEvent], split_minutes: int, sessions: int
) -> None:
    assert len(units_of(events, UnitKind.BENIGN_SESSION, split_minutes)) == sessions


def test_two_sources_naming_the_same_key_join_one_session(events: list[NormalizedEvent]) -> None:
    dave = next(
        unit for unit in units_of(events, UnitKind.BENIGN_SESSION) if "auth:12" in unit.event_ids
    )

    assert sorted(dave.event_ids) == ["auth:12", "process:8"]


def test_no_attack_event_ever_joins_a_benign_session(events: list[NormalizedEvent]) -> None:
    attack_ids = {event.event_id for event in events if event.is_attack_labelled}

    for unit in units_of(events, UnitKind.BENIGN_SESSION):
        assert not attack_ids & set(unit.event_ids)


def test_unit_identifiers_are_unique_and_do_not_depend_on_input_order(
    events: list[NormalizedEvent],
) -> None:
    forward = build_sampling_units(events, SESSION_KEY, 5, maximum_unit_events=CAP)
    backward = build_sampling_units(list(reversed(events)), SESSION_KEY, 5, maximum_unit_events=CAP)

    assert len({unit.unit_id for unit in forward}) == len(forward)
    assert {unit.unit_id: unit.event_ids for unit in forward} == {
        unit.unit_id: unit.event_ids for unit in backward
    }


def test_an_unknown_session_key_field_is_refused(events: list[NormalizedEvent]) -> None:
    with pytest.raises(InvalidConfigurationError):
        build_sampling_units(events, ("host", "colour"), 5, maximum_unit_events=CAP)


def test_a_non_positive_inactivity_split_is_refused(events: list[NormalizedEvent]) -> None:
    with pytest.raises(InvalidConfigurationError):
        build_sampling_units(events, SESSION_KEY, 0, maximum_unit_events=CAP)


def test_a_session_longer_than_the_cap_is_drawn_as_consecutive_pieces() -> None:
    session = [
        make_event(f"dns:{second}", f"09:00:{second:02d}", process="dnsmasq") for second in range(7)
    ]

    built = build_sampling_units(session, SESSION_KEY, 5, maximum_unit_events=3)

    assert [unit.event_ids for unit in built] == [
        ("dns:0", "dns:1", "dns:2"),
        ("dns:3", "dns:4", "dns:5"),
        ("dns:6",),
    ]
    assert all(unit.kind is UnitKind.BENIGN_SESSION for unit in built)


def test_an_attack_step_longer_than_the_cap_is_split_the_same_way_and_named_by_piece() -> None:
    step = [
        make_event(f"web:{second}", f"09:00:{second:02d}", run_id="fox", step_label="dirb")
        for second in range(5)
    ]

    built = build_sampling_units(step, SESSION_KEY, 5, maximum_unit_events=2)

    assert {unit.unit_id: unit.event_ids for unit in built} == {
        "fox/dirb~0": ("web:0", "web:1"),
        "fox/dirb~1": ("web:2", "web:3"),
        "fox/dirb~2": ("web:4",),
    }


def test_a_unit_within_the_cap_keeps_its_name() -> None:
    step = [
        make_event(f"web:{second}", f"09:00:0{second}", run_id="fox", step_label="dirb")
        for second in range(2)
    ]

    (unit,) = build_sampling_units(step, SESSION_KEY, 5, maximum_unit_events=2)

    assert unit.unit_id == "fox/dirb"


def test_a_cap_below_one_event_is_refused(events: list[NormalizedEvent]) -> None:
    with pytest.raises(InvalidConfigurationError):
        build_sampling_units(events, SESSION_KEY, 5, maximum_unit_events=0)
