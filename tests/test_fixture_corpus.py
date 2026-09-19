"""The fixture is the oracle for every later phase, so it is checked against hand-written facts."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="session")
def corpus_facts(fixture_root: Path) -> dict[str, Any]:
    with (fixture_root / "expected" / "corpus_facts.json").open() as handle:
        loaded: dict[str, Any] = json.load(handle)
    return loaded


@pytest.fixture(scope="session")
def label_rows(fixture_root: Path) -> list[dict[str, str]]:
    with (fixture_root / "corpus" / "labels.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def _lines(fixture_root: Path, file_name: str) -> list[str]:
    return (fixture_root / "corpus" / file_name).read_text().splitlines()


def test_each_file_has_the_line_count_the_facts_claim(
    fixture_root: Path, corpus_facts: dict[str, Any]
) -> None:
    for file_name, expected in corpus_facts["files"].items():
        assert len(_lines(fixture_root, file_name)) == expected["line_count"]


def test_the_corpus_totals_add_up(corpus_facts: dict[str, Any]) -> None:
    per_file = corpus_facts["files"].values()
    assert sum(entry["line_count"] for entry in per_file) == corpus_facts["total_line_count"]
    assert (
        sum(entry["attack_line_count"] for entry in per_file)
        == corpus_facts["total_attack_line_count"]
    )
    assert (
        corpus_facts["benign_line_count"] + corpus_facts["total_attack_line_count"]
        == corpus_facts["total_line_count"]
    )


def test_every_label_points_at_a_line_that_exists(
    fixture_root: Path, label_rows: list[dict[str, str]]
) -> None:
    for row in label_rows:
        available = len(_lines(fixture_root, row["file"]))
        assert 1 <= int(row["line_number"]) <= available


def test_no_line_is_labelled_twice(label_rows: list[dict[str, str]]) -> None:
    located = [(row["file"], row["line_number"]) for row in label_rows]
    assert len(set(located)) == len(located)


def test_the_labels_match_the_per_step_counts(
    label_rows: list[dict[str, str]], corpus_facts: dict[str, Any]
) -> None:
    counted = Counter(row["step_label"] for row in label_rows)
    assert dict(counted) == corpus_facts["events_per_step"]


def test_the_labels_match_the_per_file_attack_counts(
    label_rows: list[dict[str, str]], corpus_facts: dict[str, Any]
) -> None:
    counted = Counter(row["file"] for row in label_rows)
    for file_name, expected in corpus_facts["files"].items():
        assert counted[file_name] == expected["attack_line_count"]


def test_the_run_identifiers_match(
    label_rows: list[dict[str, str]], corpus_facts: dict[str, Any]
) -> None:
    assert sorted({row["run_id"] for row in label_rows}) == corpus_facts["attack_run_ids"]


def test_labelled_lines_are_not_the_only_ones_naming_the_compromised_account(
    fixture_root: Path, corpus_facts: dict[str, Any], label_rows: list[dict[str, str]]
) -> None:
    """The second hop comes from an internal address, so entity matching alone must miss events."""
    attacker_ip = corpus_facts["attacker_ip"]
    attack_lines = [
        _lines(fixture_root, row["file"])[int(row["line_number"]) - 1] for row in label_rows
    ]
    naming_the_attacker = [line for line in attack_lines if attacker_ip in line]
    assert 0 < len(naming_the_attacker) < len(attack_lines)


def test_a_benign_account_shares_a_command_with_the_compromised_one(
    fixture_root: Path, corpus_facts: dict[str, Any]
) -> None:
    """The contaminated-field trap: one command cannot separate benign from attack."""
    process_lines = _lines(fixture_root, "process.log")
    compromised = corpus_facts["compromised_account"]
    shared_command = "exe=/usr/bin/sudo"
    users_running_it = {
        line.split("uid=")[1].split()[0] for line in process_lines if shared_command in line
    }
    assert compromised in users_running_it
    assert users_running_it - {compromised}
