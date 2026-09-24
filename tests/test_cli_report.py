"""`bakeoff report tables` end to end: a committed run read back, decided, and written as Markdown.

The run is written by the real Parquet sink, over the fixture's five point lookups (PL-0004 is a
paraphrase of PL-0001, so four independent seeds, far below the protocol's floor of 150).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.parquet_result_sink import PER_QUERY_DIRECTORY, ParquetResultSink
from bakeoff.domain.metrics import PointLookupRetrievalMetrics, QueryOutcome, RetrievalMetrics
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.entrypoints.cli import main

QUERY_IDS = ("PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005")
RECIPROCAL_RANKS_BY_ARM_ID = {
    "a1_bm25": (1.0, 1.0, 0.5, 1.0, 1.0),
    "a2_dense": (0.2, 0.1, 0.25, 0.2, 0.1),
    "c0_oracle": (1.0, 1.0, 1.0, 1.0, 1.0),
}


def run_configuration(arm_id: str) -> RunConfiguration:
    return RunConfiguration(
        corpus_id="fixture",
        rung_size=36,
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


def write_run(
    runs_root: Path, run_id: str, arm_ids: tuple[str, ...], *, with_per_query: bool = True
) -> Path:
    sink = ParquetResultSink(
        runs_root,
        RunManifest(
            run_id=run_id,
            config_hash="abc123",
            protocol_version="1.0.0",
            corpus_manifest_hash="def456",
            code_revision="0.1.0",
            lockfile_hash="789abc",
            hardware_profile="test",
            started_at_utc=datetime(2026, 9, 24, 9, 0, tzinfo=UTC),
            swept_configuration_count_by_arm_id=dict.fromkeys(arm_ids, 1),
        ),
    )
    for arm_id in arm_ids:
        ranks = RECIPROCAL_RANKS_BY_ARM_ID[arm_id]
        mean_rank = sum(ranks) / len(ranks)
        sink.record_retrieval(
            run_configuration(arm_id),
            RetrievalMetrics(
                query_class=QueryClass.POINT_LOOKUP,
                recall_at_k={10: mean_rank},
                per_class=PointLookupRetrievalMetrics(hit_at_k={1: mean_rank}, mrr=mean_rank),
                null_score_margin=1.0,
                p50_latency_ms=2.0,
                p95_latency_ms=4.0,
                index_build_seconds=0.5,
                index_size_bytes=1024,
            ),
        )
        if with_per_query:
            sink.record_query_outcomes(
                run_configuration(arm_id),
                [
                    QueryOutcome(query_id, {"mrr": rank, "recall_at_10": rank, "hit_at_1": 1.0})
                    for query_id, rank in zip(QUERY_IDS, ranks, strict=True)
                ],
            )
    sink.commit()
    return runs_root / run_id


def report_arguments(queries: Path, output: Path, *runs: Path) -> list[str]:
    run_arguments = [argument for run in runs for argument in ("--run-directory", str(run))]
    return ["report", "tables", *run_arguments, "--queries", str(queries), "--output", str(output)]


@pytest.fixture
def queries_path(fixture_root: Path) -> Path:
    return fixture_root / "queries" / "fixture_queries.jsonl"


def test_a_reported_run_becomes_a_decision_table_and_one_table_per_cell(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "c0_oracle"))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "## Decision table" in markdown
    assert "## fixture · POINT_LOOKUP · 36" in markdown
    assert "| c0_oracle (control) | 1.000 |" in markdown
    assert "Underpowered: minimum detectable difference" in markdown
    assert "from 4 independent seeds" in markdown
    assert "fixture/POINT_LOOKUP/36" in capsys.readouterr().out


def test_cells_from_two_runs_are_read_together(tmp_path: Path, queries_path: Path) -> None:
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "c0_oracle"))
    second = write_run(tmp_path, "run-0002", ("a2_dense",))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, output, first, second)) == 0

    assert "| a2_dense |" in output.read_text(encoding="utf-8")


def test_an_arm_measured_twice_in_one_cell_is_refused(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two measurements of one arm in one cell would hand the correction an arm against itself."""
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    second = write_run(tmp_path, "run-0002", ("a1_bm25",))

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, tmp_path / "tables.md", first, second))

    assert refused.value.code == 2
    assert "measured twice" in capsys.readouterr().err


def test_a_run_without_per_query_tables_is_refused_by_name(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"), with_per_query=False)
    assert not (run / PER_QUERY_DIRECTORY).exists()

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, tmp_path / "tables.md", run))

    assert refused.value.code == 2
    assert "--selection" in capsys.readouterr().err
