"""The split is part of the ground truth: a small versioned JSON file, written once."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bakeoff.adapters.query_split_file import read_query_split, write_query_split
from bakeoff.domain.errors import MalformedSplitFileError, SplitAlreadyDrawnError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.query_split import SplitRole, draw_query_split
from query_builders import make_query

QUERIES = [
    *(make_query(f"PL-{index}", QueryClass.POINT_LOOKUP) for index in range(10)),
    *(make_query(f"CH-{index}", QueryClass.CHAIN) for index in range(5)),
    make_query("PL-0-p", QueryClass.POINT_LOOKUP, paraphrase_of="PL-0"),
]
SPLIT = draw_query_split(QUERIES, 20260918, 0.30)


def test_a_written_split_reads_back_identical(tmp_path: Path) -> None:
    path = tmp_path / "split.json"

    write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")

    assert read_query_split(path) == SPLIT


def test_the_file_names_its_version_seed_and_share(tmp_path: Path) -> None:
    path = tmp_path / "split.json"

    write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")

    written = json.loads(path.read_text())
    assert written["format_version"] == 1
    assert written["protocol_version"] == "1.0.0"
    assert written["seed"] == 20260918
    assert written["tuning_share"] == 0.30
    first = written["assignments"][0]
    assert set(first) == {"query_id", "corpus", "class", "cluster_id", "role"}


def test_the_same_split_is_written_byte_for_byte_the_same(tmp_path: Path) -> None:
    write_query_split(tmp_path / "a.json", SPLIT, QUERIES, protocol_version="1.0.0")
    write_query_split(tmp_path / "b.json", SPLIT, list(reversed(QUERIES)), protocol_version="1.0.0")

    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_a_split_that_exists_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")
    before = path.read_bytes()

    with pytest.raises(SplitAlreadyDrawnError):
        write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")

    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda document: document.update(format_version=2), "format_version"),
        (lambda document: document.pop("seed"), "seed"),
        (lambda document: document["assignments"][0].update(role="both"), "both"),
        (lambda document: document["assignments"].append(document["assignments"][0]), "twice"),
        (lambda document: document.update(assignments={}), "assignments"),
    ],
)
def test_a_malformed_split_file_is_refused(tmp_path: Path, mutate: object, fragment: str) -> None:
    path = tmp_path / "split.json"
    write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")
    document = json.loads(path.read_text())
    mutate(document)  # type: ignore[operator]
    path.write_text(json.dumps(document))

    with pytest.raises(MalformedSplitFileError, match=fragment):
        read_query_split(path)


def test_text_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    path.write_text("{")

    with pytest.raises(MalformedSplitFileError, match="JSON"):
        read_query_split(path)


def test_roles_survive_the_round_trip_per_query(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")

    restored = read_query_split(path)

    assert {q.query_id: restored.role_of(q) for q in QUERIES} == {
        q.query_id: SPLIT.role_of(q) for q in QUERIES
    }
    assert SplitRole.TUNING in restored.roles.values()


def test_a_write_that_fails_midway_leaves_no_file_and_the_split_can_still_be_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A truncated file would block the redraw and could not be read: all of it or none of it."""
    path = tmp_path / "split.json"

    def failing_dumps(*_arguments: object, **_keywords: object) -> str:
        raise RuntimeError("the disk filled up")

    with monkeypatch.context() as broken:
        broken.setattr("bakeoff.adapters.query_split_file.json.dumps", failing_dumps)
        with pytest.raises(RuntimeError):
            write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")

    assert list(tmp_path.iterdir()) == []
    write_query_split(path, SPLIT, QUERIES, protocol_version="1.0.0")
    assert read_query_split(path).roles == SPLIT.roles
