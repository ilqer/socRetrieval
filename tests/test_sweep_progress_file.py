"""The progress trail on disk: every line is there the moment `record_measured` returns.

A sweep that dies is read from this file, so a line still sitting in a buffer when the process
went down is a line the trail never had.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX, SweepProgressFile
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.domain.errors import SliceAlreadyWrittenError
from bakeoff.domain.metrics import PointLookupRetrievalMetrics, RetrievalMetrics
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.query_split import SplitRole
from bakeoff.domain.sweep_plan import MeasuredConfiguration
from bakeoff.entrypoints.compose import Composition

RUN_ID = "run-20260924T010000Z"


def measurement_of(
    composition: Composition, measured_count: int, mrr: float
) -> MeasuredConfiguration:
    run = replace(
        composition.reference_run,
        corpus_id="fixture",
        rung_size=1000,
        query_class=QueryClass.POINT_LOOKUP,
        arm_id="a1_bm25",
        arm_options=MappingProxyType({"k1": 0.9, "emit_subtokens": True}),
    )
    return MeasuredConfiguration(
        split_role=SplitRole.TUNING,
        run_configuration=run,
        metrics=RetrievalMetrics(
            query_class=QueryClass.POINT_LOOKUP,
            recall_at_k={1: 0.5},
            per_class=PointLookupRetrievalMetrics(hit_at_k={1: 0.5}, mrr=mrr),
            null_score_margin=6.0,
            p50_latency_ms=2.0,
            p95_latency_ms=4.0,
            index_build_seconds=0.25,
            index_size_bytes=4096,
        ),
        selection_metric="mrr",
        measurement_seconds=41.25,
        measured_count=measured_count,
        planned_count=2,
    )


def lines_of(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_measurement_is_on_disk_before_the_next_one_starts(
    tmp_path: Path, composition: Composition
) -> None:
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())

    progress.record_measured(measurement_of(composition, 1, mrr=0.25))
    after_first = lines_of(progress.path)
    progress.record_measured(measurement_of(composition, 2, mrr=0.75))

    assert progress.path == tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}"
    assert [line["mrr"] for line in after_first] == [0.25]
    assert [line["mrr"] for line in lines_of(progress.path)] == [0.25, 0.75]


def test_a_line_names_the_configuration_its_split_and_how_far_the_sweep_is(
    tmp_path: Path, composition: Composition
) -> None:
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())

    progress.record_measured(measurement_of(composition, 1, mrr=0.25))

    line = lines_of(progress.path)[0]
    assert line["arm_id"] == "a1_bm25"
    assert line["arm_options"] == {"k1": 0.9, "emit_subtokens": True}
    assert line["split_role"] == "tuning"
    assert (line["measured_count"], line["planned_count"]) == (1, 2)
    assert line["measurement_seconds"] == pytest.approx(41.25)
    assert datetime.fromisoformat(str(line["recorded_at_utc"])).tzinfo is not None


def test_each_measurement_is_narrated_as_one_line(tmp_path: Path, composition: Composition) -> None:
    narration = io.StringIO()
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), narration)

    progress.record_measured(measurement_of(composition, 1, mrr=0.25))

    assert narration.getvalue() == (
        'tuning 1/2  fixture/POINT_LOOKUP/1000  a1_bm25 {"emit_subtokens": true, "k1": 0.9}  '
        "mrr=0.2500  41.2 s\n"
    )


def test_a_trail_that_already_exists_is_never_appended_to(tmp_path: Path) -> None:
    (tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}").write_text("", encoding="utf-8")

    with pytest.raises(SliceAlreadyWrittenError):
        SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
