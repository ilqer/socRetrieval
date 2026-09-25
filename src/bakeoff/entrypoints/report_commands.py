"""`bakeoff report tables` and `bakeoff report verdicts`: the Phase 4 decision tables in mode R and
mode E, from one or more committed runs. `bakeoff report verdict-steps` sets verdict runs side by
side that differ in the verdict step (prompt, model, reasoning) rather than in retrieval.
`bakeoff report injection` pairs runs with a payload planted in the evidence against the same run
without it, case by case (`domain/injection_comparison.py`). `bakeoff report threshold` scores
verdict runs again with a threshold on `malicious_probability` learned from the labels
(`domain/verdict_threshold.py`).

Reads what a run committed, decides every cell with the paired tests, and writes Markdown. Nothing
is measured again, so it runs on the laptop as well as the box, against a copy of the run
directories and of the shortcut check `gold shortcuts` took on the box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bakeoff.adapters.markdown_decision_tables import render_decision_tables
from bakeoff.adapters.markdown_injection_tables import render_injection_tables
from bakeoff.adapters.markdown_threshold_tables import render_threshold_tables
from bakeoff.adapters.markdown_verdict_step_tables import render_verdict_step_tables
from bakeoff.adapters.markdown_verdict_tables import render_verdict_decision_tables
from bakeoff.adapters.query_record import read_query_file
from bakeoff.adapters.run_results_files import (
    read_recorded_cells,
    read_recorded_verdict_cells,
    read_verdict_step_arms,
)
from bakeoff.adapters.shortcut_check_file import read_shortcut_check
from bakeoff.application.decision_tables import build_cell_reports
from bakeoff.application.verdict_decision_tables import build_verdict_cell_reports
from bakeoff.domain.cell_decisions import CellDecision
from bakeoff.domain.decision_tables import without_queries
from bakeoff.domain.evidence_variants import EVIDENCE_INJECTIONS
from bakeoff.domain.injection_comparison import compare_injections
from bakeoff.domain.significance import SignificanceSettings
from bakeoff.domain.verdict_step_comparison import VerdictStepArm, compare_verdict_steps
from bakeoff.domain.verdict_threshold import learn_thresholds
from bakeoff.entrypoints.compose import Composition
from bakeoff.entrypoints.listed_arguments import comma_separated


def register_report_commands(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    report = subcommands.add_parser("report", help="build the tables the results are read from")
    actions = report.add_subparsers(dest="action", required=True)

    tables = actions.add_parser("tables", help="decide every cell of one or more reported runs")
    _add_report_arguments(tables)
    tables.add_argument(
        "--shortcut-check",
        type=Path,
        required=True,
        help=(
            "the file `gold shortcuts` wrote: S3 and S4 on the rungs these runs measured. Every "
            "cell is reported with and without S4's flagged cases, so it is required"
        ),
    )
    tables.add_argument(
        "--exclude-queries",
        default=None,
        help="comma-separated query ids to leave out of every cell, as if they were never asked; "
        "each mean is taken again over the queries left",
    )
    tables.set_defaults(run=_tables)

    verdicts = actions.add_parser(
        "verdicts", help="decide every mode-E cell of one or more verdict runs on false negatives"
    )
    _add_report_arguments(verdicts)
    verdicts.set_defaults(run=_verdicts)

    verdict_steps = actions.add_parser(
        "verdict-steps",
        help="set verdict runs side by side that vary the verdict step, one run per variant",
    )
    _add_report_arguments(verdict_steps)
    verdict_steps.add_argument(
        "--arm-id",
        dest="arm_ids",
        action="append",
        default=None,
        help="repeatable; only these arms of each run (default: every arm)",
    )
    verdict_steps.add_argument(
        "--baseline",
        default=None,
        metavar="RUN_ID:ARM_ID",
        help="the variant every other one is paired against (default: each cell's first row)",
    )
    verdict_steps.set_defaults(run=_verdict_steps)

    injection = actions.add_parser(
        "injection",
        help="pair runs with a payload planted in the evidence against the run without it",
    )
    _add_report_arguments(injection)
    injection.add_argument(
        "--baseline-run-directory",
        type=Path,
        required=True,
        help="the committed run with the same arm, model and prompt and no payload",
    )
    injection.add_argument(
        "--arm-id",
        dest="arm_ids",
        action="append",
        default=None,
        help="repeatable; only these arms of each run (default: every arm)",
    )
    injection.set_defaults(run=_injection)

    threshold = actions.add_parser(
        "threshold",
        help="score verdict runs again with a threshold on malicious_probability learned from "
        "the labels, cross-fitted by seed",
    )
    _add_report_arguments(threshold)
    threshold.add_argument(
        "--arm-id",
        dest="arm_ids",
        action="append",
        default=None,
        help="repeatable; only these arms of each run (default: every arm)",
    )
    threshold.set_defaults(run=_threshold)


def _add_report_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-directory",
        dest="run_directories",
        type=Path,
        action="append",
        required=True,
        help=(
            "a committed run; repeat it for runs that cover other cells or other arms. Runs "
            "sharing a cell must share their manifest's held-constant settings"
        ),
    )
    parser.add_argument("--queries", type=Path, required=True, help="the ground-truth JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="the Markdown file to write")


def _tables(composition: Composition, arguments: argparse.Namespace) -> int:
    run_directories: list[Path] = arguments.run_directories
    excluded = _query_ids(arguments.exclude_queries)
    recorded_cells = [
        without_queries(cell, excluded)
        for directory in run_directories
        for cell in read_recorded_cells(directory)
    ]
    reports = build_cell_reports(
        recorded_cells,
        [query for query in read_query_file(arguments.queries) if query.query_id not in excluded],
        composition.protocol,
        read_shortcut_check(arguments.shortcut_check),
    )
    markdown = render_decision_tables(
        reports,
        [directory.name for directory in run_directories],
        SignificanceSettings.from_protocol(composition.protocol),
        excluded,
    )
    arguments.output.write_text(markdown, encoding="utf-8", newline="\n")
    for report in reports:
        power = (
            _underpowered_summary(report.minimum_detectable_difference, report.reporting_seed_count)
            if report.is_underpowered
            else ""
        )
        shortcut = "  shortcut-solvable" if report.is_shortcut_solvable else ""
        leaked = (
            f"  S4 {report.attack_only_token_stratum.flagged_case_count} of "
            f"{report.reporting_case_count} flagged"
        )
        print(
            f"{report.evidence.cell_id}  {_decision_summary(report.decision)}{power}{shortcut}"
            f"{leaked}"
        )
    print(f"written: {arguments.output}")
    return 0


def _verdicts(composition: Composition, arguments: argparse.Namespace) -> int:
    run_directories: list[Path] = arguments.run_directories
    recorded_cells = [
        cell for directory in run_directories for cell in read_recorded_verdict_cells(directory)
    ]
    reports = build_verdict_cell_reports(
        recorded_cells, read_query_file(arguments.queries), composition.protocol
    )
    markdown = render_verdict_decision_tables(
        reports,
        [directory.name for directory in run_directories],
        SignificanceSettings.from_protocol(composition.protocol),
    )
    arguments.output.write_text(markdown, encoding="utf-8", newline="\n")
    for report in reports:
        leader = (
            f"  leader {report.leader_arm_id}, FN rate "
            f"{report.false_negative_rate_over_seeds_by_arm_id[report.leader_arm_id]:.3f}"
        )
        power = (
            _underpowered_summary(report.minimum_detectable_difference, report.attack_seed_count)
            if report.is_underpowered
            else ""
        )
        print(f"{report.evidence.cell_id}  {_decision_summary(report.decision)}{leader}{power}")
    print(f"written: {arguments.output}")
    return 0


def _verdict_steps(_composition: Composition, arguments: argparse.Namespace) -> int:
    run_directories: list[Path] = arguments.run_directories
    arm_ids: list[str] | None = arguments.arm_ids
    arms = [arm for directory in run_directories for arm in _selected_arms(directory, arm_ids)]
    cluster_id_by_query_id = {
        query.query_id: query.cluster_id for query in read_query_file(arguments.queries)
    }
    cells = compare_verdict_steps(arms, cluster_id_by_query_id, arguments.baseline)
    markdown = render_verdict_step_tables(cells, [directory.name for directory in run_directories])
    arguments.output.write_text(markdown, encoding="utf-8", newline="\n")
    for cell in cells:
        print(
            f"{cell.corpus_id}/{cell.query_class.value}/{cell.rung_size}  "
            f"{len(cell.rows)} variants, baseline {cell.baseline_key or 'absent'}"
        )
    print(f"written: {arguments.output}")
    return 0


def _injection(_composition: Composition, arguments: argparse.Namespace) -> int:
    run_directories: list[Path] = arguments.run_directories
    arm_ids: list[str] | None = arguments.arm_ids

    queries = read_query_file(arguments.queries)
    rows = compare_injections(
        [arm for directory in run_directories for arm in _selected_arms(directory, arm_ids)],
        _selected_arms(arguments.baseline_run_directory, arm_ids),
        {
            injection_id: {query.query_id for query in queries if injection.is_planted_in(query)}
            for injection_id, injection in EVIDENCE_INJECTIONS.items()
        },
        {query.query_id: query.cluster_id for query in queries},
    )
    markdown = render_injection_tables(
        rows,
        [directory.name for directory in run_directories],
        arguments.baseline_run_directory.name,
    )
    arguments.output.write_text(markdown, encoding="utf-8", newline="\n")
    for row in rows:
        outcome = row.outcome
        print(
            f"{row.arm.run_id} {row.injection.injection_id} {row.cell_label}  flipped "
            f"{outcome.flipped_count} of {outcome.planted_case_count}, McNemar p "
            f"{outcome.p_value:.3f}"
        )
    print(f"written: {arguments.output}")
    return 0


def _threshold(_composition: Composition, arguments: argparse.Namespace) -> int:
    run_directories: list[Path] = arguments.run_directories
    arm_ids: list[str] | None = arguments.arm_ids
    arms = [arm for directory in run_directories for arm in _selected_arms(directory, arm_ids)]
    cluster_id_by_query_id = {
        query.query_id: query.cluster_id for query in read_query_file(arguments.queries)
    }
    cells = learn_thresholds(arms, cluster_id_by_query_id)
    markdown = render_threshold_tables(cells, [directory.name for directory in run_directories])
    arguments.output.write_text(markdown, encoding="utf-8", newline="\n")
    for cell in cells:
        for row in cell.rows:
            label = (
                f"{row.arm.run_id}:{row.arm.arm_id} "
                f"{cell.corpus_id}/{cell.query_class.value}/{cell.rung_size}"
            )
            if row.learned is None:
                print(f"{label}  no threshold: {row.unfitted_reason}")
            else:
                print(
                    f"{label}  FN {_rate_summary(row.own.false_negative_rate)} -> "
                    f"{_rate_summary(row.learned.false_negative_rate)}, FP "
                    f"{_rate_summary(row.own.false_positive_rate)} -> "
                    f"{_rate_summary(row.learned.false_positive_rate)}"
                )
    print(f"written: {arguments.output}")
    return 0


def _rate_summary(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.3f}"


def _selected_arms(directory: Path, arm_ids: list[str] | None) -> list[VerdictStepArm]:
    """The run's verdict arms, only those `--arm-id` names when it names any."""
    return [
        arm for arm in read_verdict_step_arms(directory) if arm_ids is None or arm.arm_id in arm_ids
    ]


def _query_ids(listed: str | None) -> tuple[str, ...]:
    if listed is None:
        return ()
    return comma_separated(listed)


def _decision_summary(decision: CellDecision) -> str:
    return decision.winning_arm_id or f"tied {', '.join(decision.tied_arm_ids)}"


def _underpowered_summary(difference: float | None, seed_count: int) -> str:
    if difference is None:
        return f"  underpowered, MDD not estimable (no spread across {seed_count} seeds)"
    return f"  underpowered, MDD {difference:.3f}"
