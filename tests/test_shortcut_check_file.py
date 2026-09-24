"""The shortcut check on disk: written on the box, read back wherever the tables are written."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bakeoff.adapters.shortcut_check_file import read_shortcut_check, write_shortcut_check
from bakeoff.domain.errors import MalformedShortcutCheckFileError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.shortcut_check import (
    GroundTruthShortcutCheck,
    RungShortcutCheck,
    SingleFieldProbe,
)

CHECK = GroundTruthShortcutCheck(
    corpus_id="ait_lds",
    protocol_version="1.0.0",
    rungs=(
        RungShortcutCheck(
            corpus_slice=CorpusSlice("ait_lds", 1000, 20260918, "c6251c63023e", 980),
            single_field_probe=SingleFieldProbe(
                train_share=0.8,
                judged_event_count=196,
                no_field_accuracy=0.8724489795918368,
                accuracy_by_field_name={"severity": 0.9132653061224489, "host_name": 0.87},
            ),
            leaked_terms_by_query_id={"PL-0001": ("and",), "PL-0003": ()},
        ),
    ),
)


def test_a_check_reads_back_exactly_as_it_was_written(tmp_path: Path) -> None:
    path = tmp_path / "shortcut_check.json"

    write_shortcut_check(path, CHECK)

    assert read_shortcut_check(path) == CHECK


def test_a_query_that_leaks_nothing_is_written_down_as_read(tmp_path: Path) -> None:
    """Told apart from a query the check never read, which the report refuses."""
    path = tmp_path / "shortcut_check.json"

    write_shortcut_check(path, CHECK)

    rung = json.loads(path.read_text(encoding="utf-8"))["rungs"][0]
    assert rung["leaked_terms_by_query_id"]["PL-0003"] == []


def test_writing_leaves_no_partial_file_behind(tmp_path: Path) -> None:
    write_shortcut_check(tmp_path / "shortcut_check.json", CHECK)

    assert [path.name for path in tmp_path.iterdir()] == ["shortcut_check.json"]


def rewritten(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "shortcut_check.json"
    write_shortcut_check(path, CHECK)
    document = json.loads(path.read_text(encoding="utf-8"))
    document.update(changes)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_another_format_version_is_refused(tmp_path: Path) -> None:
    with pytest.raises(MalformedShortcutCheckFileError, match="format_version must be 1"):
        read_shortcut_check(rewritten(tmp_path, format_version=2))


def test_terms_that_are_not_a_list_of_text_are_refused(tmp_path: Path) -> None:
    path = rewritten(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rungs"][0]["leaked_terms_by_query_id"]["PL-0001"] = "and"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MalformedShortcutCheckFileError, match="PL-0001"):
        read_shortcut_check(path)


def test_a_rung_listed_twice_is_refused_rather_than_one_of_them_read(tmp_path: Path) -> None:
    path = rewritten(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rungs"] *= 2
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MalformedShortcutCheckFileError, match="holds a rung twice"):
        read_shortcut_check(path)


def test_a_file_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "shortcut_check.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(MalformedShortcutCheckFileError, match="not JSON"):
        read_shortcut_check(path)
