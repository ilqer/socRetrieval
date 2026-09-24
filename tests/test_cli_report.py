"""`bakeoff report tables` end to end: a committed run read back, decided, and written as Markdown.

The run is written by the real Parquet sink, over the fixture's five point lookups (PL-0004 is a
paraphrase of PL-0001, so four independent seeds, far below the protocol's floor of 150). Each
arm's Recall@10 per query is its reciprocal rank, which keeps the shortcut check on paper too. The
shortcut check file is written by hand as well: in it PL-0001 and PL-0004 leak the attacker's
address, which only attack lines hold.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.markdown_decision_tables import SHORTCUT_MARK, UNDERPOWERED_MARK
from bakeoff.adapters.parquet_result_sink import (
    MANIFEST_NAME,
    PER_QUERY_DIRECTORY,
    ParquetResultSink,
)
from bakeoff.adapters.shortcut_check_file import write_shortcut_check
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.metrics import PointLookupRetrievalMetrics, QueryOutcome, RetrievalMetrics
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.shortcut_check import (
    GroundTruthShortcutCheck,
    RungShortcutCheck,
    SingleFieldProbe,
)
from bakeoff.entrypoints.cli import main

QUERY_IDS = ("PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005")
RECIPROCAL_RANKS_BY_ARM_ID = {
    "a1_bm25": (1.0, 1.0, 0.5, 1.0, 1.0),
    "a2_dense": (0.2, 0.1, 0.25, 0.2, 0.1),
    "a4_rerank": (0.5, 0.5, 0.0, 0.5, 0.5),
    "c0_oracle": (1.0, 1.0, 1.0, 1.0, 1.0),
    "c3_time_proximity": (1.0, 1.0, 0.5, 1.0, 1.0),
}
RUNG_SIZE = 36
MANIFEST = RunManifest(
    run_id="run-0001",
    config_hash="abc123",
    protocol_version="1.0.0",
    corpus_manifest_hash="def456",
    code_revision="0.1.0",
    lockfile_hash="789abc",
    hardware_profile="test",
    started_at_utc=datetime(2026, 9, 24, 9, 0, tzinfo=UTC),
    swept_configuration_count_by_arm_id={"a1_bm25": 1},
)


LEAKED_TERMS_BY_QUERY_ID = {query_id: () for query_id in QUERY_IDS} | {
    "PL-0001": ("203.0.113.44",),
    "PL-0004": ("203.0.113.44",),
}
SHORTCUT_CHECK = GroundTruthShortcutCheck(
    corpus_id="fixture",
    protocol_version="1.0.0",
    rungs=tuple(
        RungShortcutCheck(
            corpus_slice=CorpusSlice("fixture", rung_size, 20260918, "abc", 36),
            single_field_probe=SingleFieldProbe(
                train_share=0.8,
                judged_event_count=8,
                no_field_accuracy=0.75,
                accuracy_by_field_name={"host_name": 0.75, "user_name": 0.875},
            ),
            leaked_terms_by_query_id=LEAKED_TERMS_BY_QUERY_ID,
        )
        for rung_size in (RUNG_SIZE, 360)
    ),
)


def run_configuration(arm_id: str, rung_size: int = RUNG_SIZE) -> RunConfiguration:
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


def write_run(
    runs_root: Path,
    run_id: str,
    arm_ids: tuple[str, ...],
    *,
    with_per_query: bool = True,
    rung_size: int = RUNG_SIZE,
    hardware_profile: str = MANIFEST.hardware_profile,
) -> Path:
    sink = ParquetResultSink(
        runs_root,
        replace(
            MANIFEST,
            run_id=run_id,
            hardware_profile=hardware_profile,
            swept_configuration_count_by_arm_id=dict.fromkeys(arm_ids, 1),
        ),
    )
    for arm_id in arm_ids:
        ranks = RECIPROCAL_RANKS_BY_ARM_ID[arm_id]
        mean_rank = sum(ranks) / len(ranks)
        sink.record_retrieval(
            run_configuration(arm_id, rung_size),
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
                run_configuration(arm_id, rung_size),
                [
                    QueryOutcome(query_id, {"mrr": rank, "recall_at_10": rank, "hit_at_1": 1.0})
                    for query_id, rank in zip(QUERY_IDS, ranks, strict=True)
                ],
            )
    sink.commit()
    return runs_root / run_id


def report_arguments(queries: Path, shortcut_check: Path, output: Path, *runs: Path) -> list[str]:
    run_arguments = [argument for run in runs for argument in ("--run-directory", str(run))]
    return [
        "report",
        "tables",
        *run_arguments,
        "--queries",
        str(queries),
        "--shortcut-check",
        str(shortcut_check),
        "--output",
        str(output),
    ]


@pytest.fixture
def queries_path(fixture_root: Path) -> Path:
    return fixture_root / "queries" / "fixture_queries.jsonl"


@pytest.fixture
def shortcut_check(tmp_path: Path) -> Path:
    path = tmp_path / "shortcut_check.json"
    write_shortcut_check(path, SHORTCUT_CHECK)
    return path


def test_a_reported_run_becomes_a_decision_table_and_one_table_per_cell(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "c0_oracle"))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "## Decision table" in markdown
    assert "## fixture · POINT_LOOKUP · 36" in markdown
    assert "| c0_oracle (control) | 1.000 |" in markdown
    assert "Underpowered: minimum detectable difference" in markdown
    assert "from 4 independent seeds" in markdown
    assert "fixture/POINT_LOOKUP/36" in capsys.readouterr().out


def test_cells_from_two_runs_are_read_together(
    tmp_path: Path, queries_path: Path, shortcut_check: Path
) -> None:
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "c0_oracle"))
    second = write_run(tmp_path, "run-0002", ("a2_dense",))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, first, second)) == 0

    assert "| a2_dense |" in output.read_text(encoding="utf-8")


def test_an_arm_measured_twice_in_one_cell_is_refused(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two measurements of one arm in one cell would hand the correction an arm against itself."""
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    second = write_run(tmp_path, "run-0002", ("a1_bm25",))

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, shortcut_check, tmp_path / "tables.md", first, second))

    assert refused.value.code == 2
    assert "measured twice" in capsys.readouterr().err


def test_a_run_without_per_query_tables_is_refused_by_name(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"), with_per_query=False)
    assert not (run / PER_QUERY_DIRECTORY).exists()

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, shortcut_check, tmp_path / "tables.md", run))

    assert refused.value.code == 2
    assert "--selection" in capsys.readouterr().err


def test_each_mean_is_shown_over_seeds_and_over_queries(
    tmp_path: Path, queries_path: Path, shortcut_check: Path
) -> None:
    # a1_bm25 scores 1.0 on PL-0001 and on its paraphrase PL-0004, so over the four seeds it is
    # (1.0 + 1.0 + 0.5 + 1.0) / 4 = 0.875 and over the five queries (4 x 1.0 + 0.5) / 5 = 0.900.
    # Without the two that leak the attacker's address it is (1.0 + 0.5 + 1.0) / 3 = 0.833.
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert (
        "| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) | "
        "Δ vs leader [95% CI] |" in markdown
    )
    assert "| a1_bm25 | 0.875 | 0.900 | 0.833 | leader |" in markdown


def test_leading_arms_equally_apart_on_every_seed_print_no_minimum_detectable_difference(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # a1_bm25 minus a4_rerank is 0.5 on each of the four seeds (1.0 - 0.5 three times, 0.5 - 0.0
    # once), so the paired differences have no spread and the MDD cannot be estimated from them.
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "a4_rerank"))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert (
        "MDD for a1_bm25 against a4_rerank: not estimable (no spread across 4 seeds)." in markdown
    )
    assert "Underpowered: minimum detectable difference not estimable" in markdown
    assert "0.000" not in markdown
    assert "MDD not estimable (no spread across 4 seeds)" in capsys.readouterr().out


def test_a_shortcut_near_the_best_arm_on_recall_is_marked_and_named(
    tmp_path: Path, queries_path: Path, shortcut_check: Path
) -> None:
    # c3_time_proximity recalls 0.9 at 10, as a1_bm25 does, which clears 0.9 x 0.9 = 0.81.
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "c3_time_proximity"))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    decision_row = next(line for line in markdown.splitlines() if line.startswith("| POINT_LOOKUP"))
    assert decision_row.endswith(f"{UNDERPOWERED_MARK}{SHORTCUT_MARK} |")
    assert "**Shortcut-solvable: c3_time_proximity reaches recall_at_10 0.900" in markdown
    assert "`shortcut_check.time_proximity_flag_ratio`" in markdown


def test_runs_measured_under_different_settings_are_refused_when_they_share_a_cell(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    second = write_run(tmp_path, "run-0002", ("c0_oracle",), hardware_profile="laptop")

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, shortcut_check, tmp_path / "tables.md", first, second))

    assert refused.value.code == 2
    error = capsys.readouterr().err
    assert "fixture/POINT_LOOKUP/36" in error
    assert "hardware_profile test != laptop" in error


def test_runs_measured_under_different_settings_may_cover_disjoint_cells(
    tmp_path: Path, queries_path: Path, shortcut_check: Path
) -> None:
    """No arm of one is ever paired with an arm of the other, so nothing is pooled."""
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    second = write_run(
        tmp_path, "run-0002", ("a1_bm25", "a2_dense"), rung_size=360, hardware_profile="laptop"
    )
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, first, second)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "## fixture · POINT_LOOKUP · 36" in markdown
    assert "## fixture · POINT_LOOKUP · 360" in markdown


def test_a_run_without_its_manifest_is_refused_by_name(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    (run / MANIFEST_NAME).unlink()

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, shortcut_check, tmp_path / "tables.md", run))

    assert refused.value.code == 2
    assert MANIFEST_NAME in capsys.readouterr().err


def test_every_cell_is_reported_with_and_without_the_cases_that_leak(
    tmp_path: Path, queries_path: Path, shortcut_check: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    output = tmp_path / "tables.md"

    assert main(report_arguments(queries_path, shortcut_check, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "## Shortcut checks on the ground truth" in markdown
    assert "| user_name | **0.875** |" in markdown
    assert "S4: 2 of 5 reporting cases hold an attack-only token (`203.0.113.44` in 2)." in markdown
    assert "mrr without S4 (per seed)" in markdown
    assert "S4 2 of 5 flagged" in capsys.readouterr().out


def test_the_tables_are_not_written_without_the_shortcut_check(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every cell reports with and without S4's flagged cases, which only the check can name."""
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    arguments = ["report", "tables", "--run-directory", str(run), "--queries", str(queries_path)]

    with pytest.raises(SystemExit) as refused:
        main([*arguments, "--output", str(tmp_path / "tables.md")])

    assert refused.value.code == 2
    assert "--shortcut-check" in capsys.readouterr().err


def test_a_shortcut_check_taken_under_another_protocol_is_refused(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    check = tmp_path / "shortcut_check.json"
    write_shortcut_check(check, replace(SHORTCUT_CHECK, protocol_version="0.9.0"))

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, check, tmp_path / "tables.md", run))

    assert refused.value.code == 2
    assert "taken under 0.9.0" in capsys.readouterr().err


def test_a_shortcut_check_of_other_rungs_is_refused_by_name(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    check = tmp_path / "shortcut_check.json"
    write_shortcut_check(check, replace(SHORTCUT_CHECK, rungs=SHORTCUT_CHECK.rungs[1:]))

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, check, tmp_path / "tables.md", run))

    assert refused.value.code == 2
    assert "covers rungs [360], not 36" in capsys.readouterr().err


def test_excluded_queries_leave_every_mean_and_seed_count(
    tmp_path: Path, queries_path: Path, shortcut_check: Path
) -> None:
    # Without PL-0003, where a1_bm25 scored 0.5, it scores 1.0 on every seed and every query left,
    # and the cell has three independent seeds rather than four.
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    output = tmp_path / "tables.md"

    arguments = report_arguments(queries_path, shortcut_check, output, run)
    assert main([*arguments, "--exclude-queries", "PL-0003"]) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "Left out of every cell: `PL-0003`." in markdown
    assert "| a1_bm25 | 1.000 | 1.000 |" in markdown
    assert "from 3 independent seeds" in markdown
