"""`bakeoff report verdicts` end to end: verdict runs read back, decided on false negatives, and
written as Markdown.

Each run is written by the real Parquet sink, its verdict table and its per-case table, over the
fixture's five point lookups. Three are attacks: PL-0001, its paraphrase PL-0004, and PL-0005, so
two independent attack seeds, far below the protocol's floor of 100. PL-0002 is a null case and
PL-0003 a benign one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.markdown_decision_tables import UNDERPOWERED_MARK
from bakeoff.adapters.parquet_result_sink import VERDICT_PER_CASE_DIRECTORY, ParquetResultSink
from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX
from bakeoff.domain.metrics import CaseOutcome, VerdictMetrics
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.entrypoints.cli import main

CASE_QUERY_IDS = ("PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005")
ATTACK_QUERY_IDS = frozenset({"PL-0001", "PL-0004", "PL-0005"})
MISSED_ATTACKS_BY_ARM_ID = {
    "a0_long_context": frozenset({"PL-0005"}),
    "a1_bm25": frozenset(),
    "a2_dense": frozenset({"PL-0001", "PL-0004"}),
    "c0_oracle": frozenset(),
}
INPUT_TOKENS_BY_ARM_ID = {
    "a0_long_context": 16000,
    "a1_bm25": 900,
    "a2_dense": 1400,
    "c0_oracle": 700,
}
OUTPUT_TOKENS_PER_CASE = 100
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


def run_configuration(arm_id: str) -> RunConfiguration:
    return RunConfiguration(
        corpus_id="fixture",
        rung_size=RUNG_SIZE,
        query_class=QueryClass.POINT_LOOKUP,
        arm_id=arm_id,
        arm_options=MappingProxyType({}),
        generator_model_version="local-server:qwen3-8b reasoning_effort=none",
        prompt_template_id="verdict-prompt-v2",
        evidence_block_format="jsonl",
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


def case_outcome_of(arm_id: str, query_id: str) -> CaseOutcome:
    """An attack escalated or missed as benign, or a case that is not an attack answered benign."""
    is_attack = query_id in ATTACK_QUERY_IDS
    is_missed = query_id in MISSED_ATTACKS_BY_ARM_ID[arm_id]
    return CaseOutcome(
        query_id=query_id,
        is_false_negative=is_missed if is_attack else None,
        is_missed_as_benign=is_missed if is_attack else None,
        is_false_positive=None if is_attack else False,
        has_abstained=False,
        is_correct_abstention=None,
        is_wrongful_abstention=False,
        is_unreadable_reply=False,
        answer_set_f1=None,
        citation_validity=None,
        citation_precision=None,
        citation_recall=None,
        is_gated_correct=not is_missed,
        input_token_count=INPUT_TOKENS_BY_ARM_ID[arm_id],
        output_token_count=OUTPUT_TOKENS_PER_CASE,
        gpu_seconds=1.0,
        step_recall=None,
        order_agreement_tau=None,
    )


def verdict_metrics_of(outcomes: Sequence[CaseOutcome]) -> VerdictMetrics:
    """The means the verdict table holds, from the per-case values as the scorer takes them."""
    attacks = [outcome for outcome in outcomes if outcome.is_false_negative is not None]
    false_negative_rate = sum(bool(outcome.is_false_negative) for outcome in attacks) / len(attacks)
    return VerdictMetrics(
        query_class=QueryClass.POINT_LOOKUP,
        false_negative_rate=false_negative_rate,
        missed_as_benign_rate=false_negative_rate,
        false_positive_rate=0.0,
        correct_abstention_rate=0.0,
        wrongful_abstention_rate=0.0,
        unreadable_reply_rate=0.0,
        answer_set_f1=0.0,
        citation_validity=0.0,
        citation_precision=0.0,
        citation_recall=0.0,
        gated_correctness=sum(outcome.is_gated_correct for outcome in outcomes) / len(outcomes),
        input_tokens_per_case=float(outcomes[0].input_token_count),
        output_tokens_per_case=float(OUTPUT_TOKENS_PER_CASE),
        cost_per_case=0.0,
        gpu_seconds_per_case=1.0,
        p50_latency_ms=1500.0,
        p95_latency_ms=2000.0,
    )


def write_run(
    runs_root: Path,
    run_id: str,
    arm_ids: tuple[str, ...],
    *,
    with_per_case: bool = True,
    case_query_ids: tuple[str, ...] = CASE_QUERY_IDS,
) -> Path:
    sink = ParquetResultSink(
        runs_root,
        replace(
            MANIFEST, run_id=run_id, swept_configuration_count_by_arm_id=dict.fromkeys(arm_ids, 1)
        ),
    )
    for arm_id in arm_ids:
        outcomes = [case_outcome_of(arm_id, query_id) for query_id in case_query_ids]
        sink.record_verdict(run_configuration(arm_id), verdict_metrics_of(outcomes))
        if with_per_case:
            sink.record_case_outcomes(run_configuration(arm_id), outcomes)
    sink.commit()
    return runs_root / run_id


def report_arguments(queries: Path, output: Path, *runs: Path) -> list[str]:
    run_arguments = [argument for run in runs for argument in ("--run-directory", str(run))]
    return [
        "report",
        "verdicts",
        *run_arguments,
        "--queries",
        str(queries),
        "--output",
        str(output),
    ]


@pytest.fixture
def queries_path(fixture_root: Path) -> Path:
    return fixture_root / "queries" / "fixture_queries.jsonl"


def test_a_verdict_run_becomes_a_decision_table_and_one_table_per_cell(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "c0_oracle"))
    output = tmp_path / "verdicts.md"

    assert main(report_arguments(queries_path, output, run)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "# Mode-E decision tables" in markdown
    assert "lower is better" in markdown
    assert "## Decision table" in markdown
    (decision_row,) = [line for line in markdown.splitlines() if line.startswith("| POINT_LOOKUP")]
    assert decision_row.endswith(f"(by tokens per case) {UNDERPOWERED_MARK} |")
    assert "## fixture · POINT_LOOKUP · 36" in markdown
    assert "5 cases answered, 3 of them attacks from 2 independent seeds" in markdown
    assert "Underpowered: minimum detectable difference" in markdown
    assert (
        "| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | "
        "Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | "
        "p95 latency (ms) |"
    ) in markdown
    assert "| a1_bm25 | 0.000 | 0.000 | leader | +0.000 |" in markdown
    assert "| c0_oracle (control) | 0.000 | 0.000 | — | — |" in markdown
    # MDD: a1_bm25 escalates the seed a2_dense misses and ties on the other, so the per-seed
    # differences are 1 and 0: 2.80 x sd 0.707 / sqrt(2) = 1.401.
    assert capsys.readouterr().out.splitlines()[0] == (
        "fixture/POINT_LOOKUP/36  tied a1_bm25, a2_dense  leader a1_bm25, FN rate 0.000  "
        "underpowered, MDD 1.401"
    )


def test_the_false_negative_rate_is_shown_over_seeds_and_over_cases(
    tmp_path: Path, queries_path: Path
) -> None:
    # a2_dense misses PL-0001 and its paraphrase PL-0004 and escalates PL-0005: 2 of 3 attack
    # cases, but 1 of 2 attack seeds. Its difference from the leader and its oracle gap are on
    # seeds, as the paired test counts them; the verdict table's rates are on cases, and its
    # gated correctness is the 3 of 5 cases it got right.
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "c0_oracle"))
    output = tmp_path / "verdicts.md"

    assert main(report_arguments(queries_path, output, run)) == 0

    assert (
        "| a2_dense | 0.500 | 0.667 | +0.500 | +0.500 | 0.667 | 0.000 | 0.000 | 0.600 | 1,500 | "
        "2,000 |"
    ) in output.read_text(encoding="utf-8")


def test_verdict_runs_of_other_arms_meet_in_one_cell(tmp_path: Path, queries_path: Path) -> None:
    """The mode-R arms and A0, A5, A6 are put to the generator by different plans."""
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense", "c0_oracle"))
    second = write_run(tmp_path, "run-0002", ("a0_long_context",))
    output = tmp_path / "verdicts.md"

    assert main(report_arguments(queries_path, output, first, second)) == 0

    markdown = output.read_text(encoding="utf-8")
    assert "Runs: `run-0001`, `run-0002`." in markdown
    assert "| a0_long_context | 0.500 | 0.333 | +0.500 |" in markdown


def test_runs_that_answered_different_cases_are_refused_when_they_share_a_cell(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run drawn with another `--cases-per-cell` holds other cases, and cannot be paired."""
    first = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"))
    second = write_run(
        tmp_path,
        "run-0002",
        ("a0_long_context",),
        case_query_ids=("PL-0001", "PL-0002", "PL-0004", "PL-0005"),
    )

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, tmp_path / "verdicts.md", first, second))

    assert refused.value.code == 2
    assert "answered different cases" in capsys.readouterr().err


def test_a_run_with_no_verdict_tables_is_refused_by_name(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ParquetResultSink(tmp_path, MANIFEST).commit()

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, tmp_path / "verdicts.md", tmp_path / "run-0001"))

    assert refused.value.code == 2
    assert "holds no verdict tables" in capsys.readouterr().err


def test_a_verdict_table_without_its_per_case_table_names_the_trail_to_resume_from(
    tmp_path: Path, queries_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, "run-0001", ("a1_bm25", "a2_dense"), with_per_case=False)
    assert not (run / VERDICT_PER_CASE_DIRECTORY).exists()

    with pytest.raises(SystemExit) as refused:
        main(report_arguments(queries_path, tmp_path / "verdicts.md", run))

    assert refused.value.code == 2
    error = capsys.readouterr().err
    assert f"--resume-from {tmp_path / f'run-0001{PROGRESS_SUFFIX}'}" in error
