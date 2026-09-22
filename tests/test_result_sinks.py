"""One contract, two implementations, and the all-or-nothing rule that makes a table defensible."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import duckdb
import pytest

from bakeoff.adapters.in_memory_result_sink import InMemoryResultSink
from bakeoff.adapters.parquet_result_sink import (
    MANIFEST_NAME,
    RETRIEVAL_DIRECTORY,
    ParquetResultSink,
)
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.metrics import PointLookupRetrievalMetrics, RetrievalMetrics
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.result_rows import results_table_name, retrieval_result_row
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.run_manifest import RunManifest

MANIFEST = RunManifest(
    run_id="run-0001",
    config_hash="abc123",
    protocol_version="1.0.0",
    corpus_manifest_hash="def456",
    code_revision="0.1.0",
    lockfile_hash="789abc",
    hardware_profile="test",
    started_at_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
    swept_configuration_count_by_arm_id={"a1_bm25": 5120, "a2_dense": 12},
)


def run_configuration(arm_id: str = "a1_bm25", rung_size: int = 1000) -> RunConfiguration:
    return RunConfiguration(
        corpus_id="fixture",
        rung_size=rung_size,
        query_class=QueryClass.POINT_LOOKUP,
        arm_id=arm_id,
        arm_options=MappingProxyType({}),
        generator_model_version="none",
        prompt_template_id="none",
        evidence_block_format="none",
        generator_temperature=0.0,
        generator_max_output_tokens=4000,
        corpus_record_id="r1",
        corpus_manifest_hash="def456",
        rung_manifest_hash="ghi789",
        subsample_seed=20260918,
        normalisation_revision="0.1.0",
        template_miner_config_hash="jkl012",
        evidence_ordering_rule="chronological_by_timestamp",
        per_event_token_cap=512,
        hardware_profile="test",
        lockfile_hash="789abc",
    )


def metrics_of(mrr: float = 0.75) -> RetrievalMetrics:
    return RetrievalMetrics(
        query_class=QueryClass.POINT_LOOKUP,
        recall_at_k={1: 0.5, 5: 1.0},
        per_class=PointLookupRetrievalMetrics(hit_at_k={1: 0.5, 5: 1.0}, mrr=mrr),
        null_score_margin=6.0,
        p50_latency_ms=2.0,
        p95_latency_ms=4.0,
        index_build_seconds=0.25,
        index_size_bytes=4096,
    )


def test_a_row_carries_the_cell_that_produced_it_then_the_numbers() -> None:
    row = retrieval_result_row(run_configuration(), metrics_of())

    assert row["corpus_id"] == "fixture"
    assert row["query_class"] == "POINT_LOOKUP"
    assert row["rung_size"] == 1000
    assert row["arm_id"] == "a1_bm25"
    assert row["config_hash"] == run_configuration().config_hash
    assert row["recall_at_1"] == pytest.approx(0.5)
    assert row["hit_at_5"] == pytest.approx(1.0)
    assert row["mrr"] == pytest.approx(0.75)


def test_a_mapping_of_depths_becomes_one_column_each() -> None:
    """A results table with a nested column is a table nothing can group by."""
    row = retrieval_result_row(run_configuration(), metrics_of())

    assert {"recall_at_1", "recall_at_5", "hit_at_1", "hit_at_5"} <= set(row)
    assert "recall_at_k" not in row


def test_one_table_per_corpus_class_and_rung() -> None:
    assert results_table_name(run_configuration(rung_size=1000)) == "fixture__POINT_LOOKUP__1000"
    assert results_table_name(run_configuration(rung_size=10000)) == "fixture__POINT_LOOKUP__10000"


def test_what_was_recorded_and_never_committed_was_never_written() -> None:
    sink = InMemoryResultSink()

    sink.record_retrieval(run_configuration(), metrics_of())

    assert sink.table_names == ()


def test_committing_publishes_every_arm_of_the_cell() -> None:
    sink = InMemoryResultSink()
    sink.record_retrieval(run_configuration("a1_bm25"), metrics_of(0.75))
    sink.record_retrieval(run_configuration("a2_dense"), metrics_of(0.50))

    sink.commit()

    rows = sink.rows_of("fixture__POINT_LOOKUP__1000")
    assert [row["arm_id"] for row in rows] == ["a1_bm25", "a2_dense"]


def test_the_parquet_run_holds_its_manifest_and_one_file_per_cell(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(rung_size=1000), metrics_of())
    sink.record_retrieval(run_configuration(rung_size=10000), metrics_of())

    sink.commit()

    run = tmp_path / "run-0001"
    manifest = json.loads((run / MANIFEST_NAME).read_text())
    assert manifest["config_hash"] == "abc123"
    assert manifest["started_at_utc"] == "2026-03-01T09:00:00+00:00"
    # An arm that tried 5,120 configurations had more chances to look good than one that tried
    # twelve. The asymmetry is legitimate; burying it in a build phase is not.
    assert manifest["swept_configuration_count_by_arm_id"] == {"a1_bm25": 5120, "a2_dense": 12}
    assert sorted(path.name for path in (run / RETRIEVAL_DIRECTORY).iterdir()) == [
        "fixture__POINT_LOOKUP__1000.parquet",
        "fixture__POINT_LOOKUP__10000.parquet",
    ]


def test_the_written_table_reads_back_as_columns(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())
    sink.commit()

    written = tmp_path / "run-0001" / RETRIEVAL_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet"
    rows = duckdb.connect().execute(f"SELECT mrr, arm_id FROM '{written}'").fetchall()

    assert rows == [(0.75, "a1_bm25")]


def test_nothing_reaches_the_disk_before_the_commit(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)

    sink.record_retrieval(run_configuration(), metrics_of())

    assert list(tmp_path.iterdir()) == []


def test_a_commit_that_fails_midway_leaves_no_readable_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run directory a reader would happily load, holding a third of the comparison, is worse
    than no run directory at all."""
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())

    def fail(*_arguments: object, **_keywords: object) -> None:
        raise OSError("the disk filled up")

    monkeypatch.setattr("bakeoff.adapters.parquet_result_sink._write_parquet", fail)
    with pytest.raises(OSError, match="disk filled up"):
        sink.commit()

    assert list(tmp_path.iterdir()) == []


def test_a_committed_run_is_never_overwritten(tmp_path: Path) -> None:
    def write() -> None:
        sink = ParquetResultSink(tmp_path, MANIFEST)
        sink.record_retrieval(run_configuration(), metrics_of())
        sink.commit()

    write()

    with pytest.raises(SliceAlreadyWrittenError, match="never overwritten"):
        write()


def test_a_run_without_a_zone_on_its_start_time_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="timezone"):
        RunManifest(
            run_id="run-0002",
            config_hash="abc",
            protocol_version="1.0.0",
            corpus_manifest_hash="def",
            code_revision="0.1.0",
            lockfile_hash="789",
            hardware_profile="test",
            started_at_utc=datetime(2026, 3, 1, 9, 0),  # noqa: DTZ001
            swept_configuration_count_by_arm_id={"a1_bm25": 1},
        )


def test_an_arm_that_swept_nothing_could_not_have_reported_a_configuration() -> None:
    with pytest.raises(InvalidConfigurationError, match="a1_bm25"):
        RunManifest(
            run_id="run-0003",
            config_hash="abc",
            protocol_version="1.0.0",
            corpus_manifest_hash="def",
            code_revision="0.1.0",
            lockfile_hash="789",
            hardware_profile="test",
            started_at_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
            swept_configuration_count_by_arm_id={"a1_bm25": 0},
        )
