"""`bakeoff report threshold` end to end: one verdict run of C0 read back and scored again with a
threshold learned from the labels.

Over the fixture's five point lookups: PL-0001 and its paraphrase PL-0004 are one attack seed,
PL-0005 another; PL-0002 is a null case and PL-0003 a benign one. With one benign seed no threshold
can be fitted, and the table says so. The first test adds PL-0006 and PL-0007, benign cases outside
the query file, each its own seed, so a threshold is fitted.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bakeoff.adapters.parquet_result_sink import (
    VERDICT_DIRECTORY,
    VERDICT_PER_CASE_DIRECTORY,
    ParquetResultSink,
)
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.entrypoints.cli import main

TABLE_NAME = "fixture__POINT_LOOKUP__36.parquet"
ATTACK_QUERY_IDS = ("PL-0001", "PL-0004", "PL-0005")
MANIFEST = RunManifest(
    run_id="run-0024",
    config_hash="abc123",
    protocol_version="1.0.0",
    corpus_manifest_hash="def456",
    code_revision="0.1.0",
    lockfile_hash="789abc",
    hardware_profile="test",
    started_at_utc=datetime(2026, 9, 24, 9, 0, tzinfo=UTC),
    swept_configuration_count_by_arm_id={"c0_oracle": 1},
)


def write_run(runs_root: Path, run_id: str, probability_by_query_id: dict[str, float]) -> Path:
    """Every attack missed by the model's own label; every other case called benign."""
    ParquetResultSink(runs_root, replace(MANIFEST, run_id=run_id)).commit()
    run = runs_root / run_id
    cell = {"corpus_id": "fixture", "query_class": "POINT_LOOKUP", "rung_size": 36}
    arm = {
        "arm_id": "c0_oracle",
        "generator_model_version": "local-server:qwen3-8b reasoning_effort=none",
        "prompt_template_id": "verdict-prompt-v2",
    }
    cases = []
    for query_id in ("PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005", "PL-0006", "PL-0007"):
        if query_id not in probability_by_query_id and query_id != "PL-0002":
            continue
        is_attack = query_id in ATTACK_QUERY_IDS
        is_null = query_id == "PL-0002"
        cases.append(
            {
                **cell,
                **arm,
                "query_id": query_id,
                "is_false_negative": True if is_attack else None,
                "is_false_positive": None if is_attack or is_null else False,
                "has_abstained": is_null,
                "is_unreadable_reply": False,
                "malicious_probability": probability_by_query_id.get(query_id),
            }
        )
    verdict = {
        **cell,
        **arm,
        "false_negative_rate": 1.0,
        "false_positive_rate": 0.0,
        "unreadable_reply_rate": 0.0,
        "input_tokens_per_case": 900.0,
        "output_tokens_per_case": 100.0,
        "p95_latency_ms": 1500.0,
    }
    for directory, rows in ((VERDICT_DIRECTORY, [verdict]), (VERDICT_PER_CASE_DIRECTORY, cases)):
        (run / directory).mkdir()
        pq.write_table(pa.Table.from_pylist(rows), run / directory / TABLE_NAME)
    return run


@pytest.fixture
def queries_path(fixture_root: Path) -> Path:
    return fixture_root / "queries" / "fixture_queries.jsonl"


def report(run: Path, queries_path: Path, output: Path) -> int:
    return main(
        [
            "report",
            "threshold",
            "--run-directory",
            str(run),
            "--queries",
            str(queries_path),
            "--output",
            str(output),
        ]
    )


def test_a_threshold_learned_from_the_labels_catches_what_the_model_s_label_missed(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(
        tmp_path,
        "run-0024",
        {
            "PL-0001": 0.03,
            "PL-0004": 0.03,
            "PL-0005": 0.04,
            "PL-0003": 0.0,
            "PL-0006": 0.001,
            "PL-0007": 0.0,
        },
    )
    output = tmp_path / "threshold.md"

    assert report(run, queries_path, output) == 0

    [row] = (
        line
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `run-0024`")
    )
    assert "| 6 (6) | 1.000 (3/3) | 0.000 (0/3) | 0.000 (0/3) | 0.000 (0/3) |" in row
    # PL-0001 and PL-0004 are one seed, so two attack seeds were won, of five seeds.
    assert "| 2 / 0 of 5 | 0.500 |" in row
    printed = capsys.readouterr().out
    assert "run-0024:c0_oracle fixture/POINT_LOOKUP/36  FN 1.000 -> 0.000, FP 0.000 -> 0.000" in (
        printed
    )


def test_with_one_benign_seed_no_threshold_is_fitted_and_the_table_says_why(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(
        tmp_path, "run-0024", {"PL-0001": 0.02, "PL-0004": 0.03, "PL-0005": 0.04, "PL-0003": 0.0}
    )
    output = tmp_path / "threshold.md"

    assert report(run, queries_path, output) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "| 4 (4) | 1.000 (3/3) | 0.000 (0/1) | n/a | n/a | n/a |" in markdown
    assert "- `run-0024:c0_oracle`: 2 attack seed(s) and 1 other seed(s)" in markdown
    assert "no threshold: 2 attack seed(s) and 1 other seed(s)" in capsys.readouterr().out
