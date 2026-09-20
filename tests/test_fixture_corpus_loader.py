"""The loader is checked against the hand-computed facts, never against its own output."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.domain.errors import CorpusNotAvailableError, DanglingLabelError
from bakeoff.domain.events import NormalizedEvent

STEP_ORDER = ("T1110.001", "T1078", "T1021.004", "T1048")


@pytest.fixture(scope="module")
def corpus_directory(fixture_root: Path) -> Path:
    return fixture_root / "corpus"


@pytest.fixture(scope="module")
def facts(fixture_root: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (fixture_root / "expected" / "corpus_facts.json").read_text()
    )
    return loaded


@pytest.fixture(scope="module")
def events(corpus_directory: Path) -> list[NormalizedEvent]:
    return list(FixtureCorpusLoader().load(corpus_directory))


def test_every_line_of_both_files_becomes_one_event(
    events: list[NormalizedEvent], facts: dict[str, Any]
) -> None:
    assert len(events) == facts["total_line_count"]
    assert len({event.event_id for event in events}) == len(events)


def test_the_labels_file_marks_exactly_the_attack_events(
    events: list[NormalizedEvent], facts: dict[str, Any]
) -> None:
    attack = [event for event in events if event.is_attack_labelled]

    assert len(attack) == facts["total_attack_line_count"]
    assert len(events) - len(attack) == facts["benign_line_count"]


def test_each_attack_step_has_the_event_count_worked_out_by_hand(
    events: list[NormalizedEvent], facts: dict[str, Any]
) -> None:
    per_step = Counter(event.labels.step_label for event in events if event.labels is not None)

    assert dict(per_step) == facts["events_per_step"]


def test_events_come_out_in_timestamp_order_not_file_order(events: list[NormalizedEvent]) -> None:
    """The attack lines sit at the end of auth.log; sorting by file position would misorder them."""
    timestamps = [event.timestamp_utc for event in events]

    assert timestamps == sorted(timestamps)


def test_the_attack_run_replays_its_four_steps_in_order(events: list[NormalizedEvent]) -> None:
    chain = [
        event.labels.step_label
        for event in events
        if event.labels is not None and event.labels.run_id == "r1"
    ]
    first_seen = tuple(dict.fromkeys(chain))

    assert first_seen == STEP_ORDER
    assert chain == sorted(chain, key=STEP_ORDER.index)


def test_the_second_hop_is_labelled_but_does_not_name_the_attacker_address(
    events: list[NormalizedEvent], facts: dict[str, Any]
) -> None:
    hop = next(
        event
        for event in events
        if event.labels is not None
        and event.labels.step_label == "T1021.004"
        and event.source_system == "auth"
    )

    assert hop.entities.source_ip == "10.1.0.9"
    assert facts["attacker_ip"] not in hop.raw_line


def test_the_same_command_appears_on_a_benign_and_a_compromised_account(
    events: list[NormalizedEvent], facts: dict[str, Any]
) -> None:
    sudo_users = {
        event.entities.user_name
        for event in events
        if event.source_system == "process" and event.entities.process_name == "sudo"
    }

    assert facts["compromised_account"] in sudo_users
    assert sudo_users & set(facts["benign_accounts"])


def test_the_loader_names_its_corpus() -> None:
    assert FixtureCorpusLoader().corpus_id == "fixture"


def test_a_missing_directory_is_reported_as_an_unavailable_corpus(tmp_path: Path) -> None:
    with pytest.raises(CorpusNotAvailableError):
        list(FixtureCorpusLoader().load(tmp_path / "absent"))


def test_a_label_that_points_past_the_end_of_its_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "auth.log").write_text(
        "2026-03-01T09:00:01Z intranet sshd[1]: Accepted password for a from 10.0.0.1 port 1 ssh2\n"
    )
    (tmp_path / "labels.csv").write_text(
        "file,line_number,run_id,step_label\nauth.log,9,r1,T1078\n"
    )

    with pytest.raises(DanglingLabelError):
        list(FixtureCorpusLoader().load(tmp_path))
