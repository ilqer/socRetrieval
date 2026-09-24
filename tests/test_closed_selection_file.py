"""A closed selection pinned to what it was closed on, and refused anywhere else.

The digests read parsed content, so what a plan or split says decides them and how the file
happens to be spelled on this machine does not: git on Windows checks text out with CRLF, and the
Mac that authored the file wrote LF.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.closed_selection_file import (
    SelectionPin,
    digest_plan_file,
    digest_split_file,
    read_closed_selection,
    render_closed_selection,
    require_selection_closed_on,
)
from bakeoff.domain.errors import SelectionSplitViolationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.sweep_plan import ClosedSelection, SelectedConfiguration

PLAN = (
    "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
    "[[arms]]\narm_id = 'a1_bm25'\noptions = [{ k1 = 0.9 }, { k1 = 1.2 }]\n"
)
SPLIT = '{\n  "format_version": 1,\n  "seed": 7,\n  "assignments": []\n}\n'
PIN = SelectionPin(corpus_id="fixture", plan_digest="p" * 64, split_digest="s" * 64)
SELECTION = ClosedSelection(
    corpus_id="fixture",
    chosen=(
        SelectedConfiguration(
            arm_id="a1_bm25",
            rung_size=36,
            query_class=QueryClass.POINT_LOOKUP,
            options=MappingProxyType({"k1": 1.2}),
            selection_metric="mrr",
            selection_score=0.8,
            swept_configuration_count=2,
        ),
    ),
)


def written(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def test_a_plan_digest_reads_what_the_plan_says_not_how_it_is_spelled(tmp_path: Path) -> None:
    original = digest_plan_file(written(tmp_path, "plan.toml", PLAN))
    crlf = digest_plan_file(written(tmp_path, "crlf.toml", PLAN.replace("\n", "\r\n")))
    commented = digest_plan_file(written(tmp_path, "commented.toml", "# why\n" + PLAN))
    changed = digest_plan_file(written(tmp_path, "changed.toml", PLAN.replace("1.2", "1.5")))

    assert original == crlf == commented
    assert changed != original


def test_a_split_digest_survives_a_checkout_that_turned_its_line_endings(tmp_path: Path) -> None:
    original = digest_split_file(written(tmp_path, "split.json", SPLIT))
    crlf = digest_split_file(written(tmp_path, "crlf.json", SPLIT.replace("\n", "\r\n")))
    redrawn = digest_split_file(written(tmp_path, "redrawn.json", SPLIT.replace("7", "8")))

    assert original == crlf
    assert redrawn != original


def test_a_rendered_selection_reads_back_with_its_pin(tmp_path: Path) -> None:
    path = written(
        tmp_path, "selection.json", render_closed_selection(SELECTION, PIN, reported=True)
    )

    recorded = read_closed_selection(path)

    assert recorded.pin == PIN
    assert recorded.missing_pin_keys == ()
    assert (
        require_selection_closed_on(recorded, PIN, is_plan_compared=True, is_unpinned_allowed=False)
        == SELECTION
    )


def test_a_selection_closed_on_another_split_is_refused_whatever_the_plan(tmp_path: Path) -> None:
    path = written(
        tmp_path, "selection.json", render_closed_selection(SELECTION, PIN, reported=True)
    )
    elsewhere = SelectionPin(corpus_id="fixture", plan_digest="q" * 64, split_digest="t" * 64)

    with pytest.raises(SelectionSplitViolationError, match="split_digest") as refused:
        require_selection_closed_on(
            read_closed_selection(path),
            elsewhere,
            is_plan_compared=False,
            is_unpinned_allowed=False,
        )

    assert "plan_digest" not in str(refused.value)


def test_an_unpinned_selection_is_refused_by_name_unless_allowed(tmp_path: Path) -> None:
    path = written(tmp_path, "old.json", render_closed_selection(SELECTION, None, reported=True))
    recorded = read_closed_selection(path)

    with pytest.raises(SelectionSplitViolationError, match="corpus_id, plan_digest, split_digest"):
        require_selection_closed_on(recorded, PIN, is_plan_compared=True, is_unpinned_allowed=False)

    selection = require_selection_closed_on(
        recorded, PIN, is_plan_compared=True, is_unpinned_allowed=True
    )
    assert (selection.corpus_id, recorded.pin) == ("fixture", None)
