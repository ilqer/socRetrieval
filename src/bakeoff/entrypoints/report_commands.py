"""`bakeoff report tables` and `bakeoff report verdicts`: the Phase 4 decision tables in mode R and
mode E, from one or more committed runs.

Reads what a run committed, decides every cell with the paired tests, and writes Markdown. Nothing
is measured again, so it runs on the laptop as well as the box, against a copy of the run
directories and of the shortcut check `gold shortcuts` took on the box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bakeoff.adapters.markdown_decision_tables import render_decision_tables
from bakeoff.adapters.markdown_verdict_tables import render_verdict_decision_tables
from bakeoff.adapters.query_record import read_query_file
from bakeoff.adapters.run_results_files import read_recorded_cells, read_recorded_verdict_cells
from bakeoff.adapters.shortcut_check_file import read_shortcut_check
from bakeoff.application.decision_tables import build_cell_reports
from bakeoff.application.verdict_decision_tables import build_verdict_cell_reports
from bakeoff.domain.cell_decisions import CellDecision
from bakeoff.domain.significance import SignificanceSettings
from bakeoff.entrypoints.compose import Composition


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
    tables.set_defaults(run=_tables)

    verdicts = actions.add_parser(
        "verdicts", help="decide every mode-E cell of one or more verdict runs on false negatives"
    )
    _add_report_arguments(verdicts)
    verdicts.set_defaults(run=_verdicts)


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
    recorded_cells = [
        cell for directory in run_directories for cell in read_recorded_cells(directory)
    ]
    reports = build_cell_reports(
        recorded_cells,
        read_query_file(arguments.queries),
        composition.protocol,
        read_shortcut_check(arguments.shortcut_check),
    )
    markdown = render_decision_tables(
        reports,
        [directory.name for directory in run_directories],
        SignificanceSettings.from_protocol(composition.protocol),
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


def _decision_summary(decision: CellDecision) -> str:
    return decision.winning_arm_id or f"tied {', '.join(decision.tied_arm_ids)}"


def _underpowered_summary(difference: float | None, seed_count: int) -> str:
    if difference is None:
        return f"  underpowered, MDD not estimable (no spread across {seed_count} seeds)"
    return f"  underpowered, MDD {difference:.3f}"
