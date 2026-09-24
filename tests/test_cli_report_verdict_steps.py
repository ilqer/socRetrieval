"""`bakeoff report verdict-steps` end to end: two verdict runs of C0, one without
`malicious_probability` (as runs before it was recorded are), read back and set side by side.

Over the fixture's five point lookups: PL-0001 and its paraphrase PL-0004 are one attack seed,
PL-0005 another; PL-0002 is a null case and PL-0003 a benign one.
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


def write_run(
    runs_root: Path,
    run_id: str,
    prompt_template_id: str,
    missed: frozenset[str],
    probability_by_query_id: dict[str, float] | None,
) -> Path:
    ParquetResultSink(runs_root, replace(MANIFEST, run_id=run_id)).commit()
    run = runs_root / run_id
    cell = {"corpus_id": "fixture", "query_class": "POINT_LOOKUP", "rung_size": 36}
    arm = {
        "arm_id": "c0_oracle",
        "generator_model_version": "local-server:qwen3-8b reasoning_effort=none",
        "prompt_template_id": prompt_template_id,
    }
    cases = []
    for query_id in ("PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005"):
        is_attack = query_id in ATTACK_QUERY_IDS
        is_null = query_id == "PL-0002"
        row: dict[str, object] = {
            **cell,
            **arm,
            "query_id": query_id,
            "is_false_negative": (query_id in missed) if is_attack else None,
            "is_false_positive": None if is_attack or is_null else False,
            "has_abstained": is_null,
            "is_unreadable_reply": False,
        }
        if probability_by_query_id is not None:
            row["malicious_probability"] = probability_by_query_id.get(query_id)
        cases.append(row)
    attack_count = len(ATTACK_QUERY_IDS)
    verdict = {
        **cell,
        **arm,
        "false_negative_rate": len(missed) / attack_count,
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


def test_two_variants_of_the_verdict_step_are_set_side_by_side(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = write_run(
        tmp_path, "run-0024", "verdict-prompt-v2", frozenset(ATTACK_QUERY_IDS), None
    )
    variant = write_run(
        tmp_path,
        "run-0025",
        "verdict-prompt-v3",
        frozenset(),
        {"PL-0001": 0.9, "PL-0004": 0.8, "PL-0005": 0.7, "PL-0003": 0.2},
    )
    output = tmp_path / "verdict_steps.md"

    assert (
        main(
            [
                "report",
                "verdict-steps",
                "--run-directory",
                str(baseline),
                "--run-directory",
                str(variant),
                "--queries",
                str(queries_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    markdown = output.read_text(encoding="utf-8")
    assert "Baseline `run-0024:c0_oracle`." in markdown
    baseline_row, variant_row = (
        line for line in markdown.splitlines() if line.startswith("| `run-00")
    )
    assert "| n/a | baseline |" in baseline_row
    assert "`verdict-prompt-v3`" in variant_row
    assert "| 1.000 (4) |" in variant_row
    # PL-0002 was abstained on by both, so four cases from three seeds are paired; the variant
    # escalated both attack seeds the baseline missed.
    assert "| 4 (3 seeds) | 2 / 0 | 0.500 |" in variant_row
    assert "fixture/POINT_LOOKUP/36  2 variants" in capsys.readouterr().out
