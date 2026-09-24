"""The progress trail on disk: every line is there the moment `record_measured` returns, and
reads back as exactly what a resumed sweep needs of it.

A sweep that dies is read from this file, so a line still sitting in a buffer when the process
went down is a line the trail never had, and a measurement that reads back differently from how it
was written is a score selection would close on without anyone having measured it.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.sweep_progress_file import (
    PROGRESS_SUFFIX,
    SweepProgressFile,
    read_sweep_trail,
)
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.metrics import (
    ChainRetrievalMetrics,
    ClassRetrievalMetrics,
    PointLookupRetrievalMetrics,
    PrecedentRetrievalMetrics,
    RetrievalMetrics,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.query_split import SplitRole
from bakeoff.domain.sweep_plan import MeasuredConfiguration
from bakeoff.entrypoints.compose import Composition

RUN_ID = "run-20260924T010000Z"

PER_CLASS_BY_CLASS: dict[QueryClass, ClassRetrievalMetrics] = {
    QueryClass.POINT_LOOKUP: PointLookupRetrievalMetrics(
        hit_at_k={1: 0.40404040404040403, 5: 0.5858585858585859}, mrr=0.5082413258516638
    ),
    QueryClass.PRECEDENT: PrecedentRetrievalMetrics(
        ndcg_at_10=0.18946739528585096, incident_recall_at_10=1 / 3
    ),
    QueryClass.CHAIN: ChainRetrievalMetrics(
        step_recall_at_k={1: 0.0, 10: 0.8333333333333334, 100: 1.0},
        all_steps_found_at_k={1: 0.0, 10: 0.0, 100: 1.0},
    ),
}
"""Numbers that use every digit a double has, so a trail that rounded one would not read back."""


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
        cell_digest="d" * 64,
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
        is_reused=False,
        measured_count=measured_count,
        planned_count=2,
    )


def measurement_in(composition: Composition, query_class: QueryClass) -> MeasuredConfiguration:
    """A measurement of the class's own shape, with costs as a real sweep records them."""
    measured = measurement_of(composition, 1, mrr=0.25)
    return replace(
        measured,
        run_configuration=replace(measured.run_configuration, query_class=query_class),
        metrics=RetrievalMetrics(
            query_class=query_class,
            recall_at_k={1: 0.11315536315536316, 10: 0.4855357141544611, 100: 0.8562480821438557},
            per_class=PER_CLASS_BY_CLASS[query_class],
            null_score_margin=-0.06010317368172491,
            p50_latency_ms=32.00000000651926,
            p95_latency_ms=125.0,
            index_build_seconds=24.63972963578239,
            index_size_bytes=40800256,
        ),
        measurement_seconds=34.48399999999674,
    )


def lines_of(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def append_line(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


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
    assert line["arm_cell_id"] == "fixture/POINT_LOOKUP/1000/a1_bm25"
    assert line["arm_options"] == {"k1": 0.9, "emit_subtokens": True}
    assert line["split_role"] == "tuning"
    assert line["cell_digest"] == "d" * 64
    assert line["is_reused"] is False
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


def test_a_measurement_reused_from_an_earlier_trail_is_narrated_as_reused(
    tmp_path: Path, composition: Composition
) -> None:
    """Its seconds are what measuring it took the first time, which nobody should read as this
    sweep's pace."""
    narration = io.StringIO()
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), narration)

    progress.record_measured(replace(measurement_of(composition, 1, mrr=0.25), is_reused=True))

    assert narration.getvalue().endswith("mrr=0.2500  41.2 s  reused from a trail\n")
    assert lines_of(progress.path)[0]["is_reused"] is True


def test_a_trail_that_already_exists_is_never_appended_to(tmp_path: Path) -> None:
    (tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}").write_text("", encoding="utf-8")

    with pytest.raises(SliceAlreadyWrittenError):
        SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())


@pytest.mark.parametrize("query_class", list(QueryClass))
def test_a_measurement_reads_back_as_exactly_what_the_trail_keeps_of_it(
    tmp_path: Path, composition: Composition, query_class: QueryClass
) -> None:
    """Every metric to the last digit and every cost as it was recorded, so selection closes on
    the scores it would have closed on and a reused configuration costs what it cost."""
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    written = measurement_in(composition, query_class)

    progress.record_measured(written)

    assert read_sweep_trail(progress.path) == (written.recorded,)


def test_a_line_the_sweep_died_while_writing_is_not_a_measurement(
    tmp_path: Path, composition: Composition
) -> None:
    """Every record ends with a newline, so a last line without one was cut off mid-write; its
    configuration is measured again rather than read from half a record."""
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    progress.record_measured(measurement_of(composition, 1, mrr=0.25))
    append_line(progress.path, '{"arm_cell_id": "fixture/POINT_LOOKUP/1000/a1_bm25", "hit_at_1"')

    assert len(read_sweep_trail(progress.path)) == 1


def test_a_line_that_cannot_be_read_refuses_the_whole_trail(
    tmp_path: Path, composition: Composition
) -> None:
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    progress.record_measured(measurement_of(composition, 1, mrr=0.25))
    record = lines_of(progress.path)[0]
    del record["mrr"]
    append_line(progress.path, json.dumps(record) + "\n")

    with pytest.raises(InvalidConfigurationError, match=f"{PROGRESS_SUFFIX}:2: the row has no mrr"):
        read_sweep_trail(progress.path)


def test_a_trail_written_before_trails_named_the_cell_digest_is_refused(
    tmp_path: Path, composition: Composition
) -> None:
    """Such a line says which configuration it measured but not on which queries or which build
    of the rung, so nothing can say it would measure the same again."""
    progress = SweepProgressFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    progress.record_measured(measurement_of(composition, 1, mrr=0.25))
    record = lines_of(progress.path)[0]
    without_digest = {key: value for key, value in record.items() if key != "cell_digest"}
    older = tmp_path / f"run-20260924T000000Z{PROGRESS_SUFFIX}"
    append_line(older, json.dumps(without_digest) + "\n")

    with pytest.raises(InvalidConfigurationError, match="cannot be resumed from"):
        read_sweep_trail(older)


def test_a_generation_trail_is_not_mistaken_for_a_sweep_trail(tmp_path: Path) -> None:
    generation_trail = tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}"
    generation_trail.write_text(
        json.dumps({"arm_cell_id": "fixture/POINT_LOOKUP/36/a1_bm25", "prompt_digest": "d" * 64})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(InvalidConfigurationError, match="not a sweep trail"):
        read_sweep_trail(generation_trail)
