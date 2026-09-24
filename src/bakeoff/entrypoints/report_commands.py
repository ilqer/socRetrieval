"""`bakeoff report tables`: the Phase 4 decision tables from one or more reported runs.

Reads what a run committed, decides every cell with the paired tests, and writes Markdown. Nothing
is measured again, so it runs on the laptop as well as the box, against a copy of the run
directories.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bakeoff.adapters.markdown_decision_tables import render_decision_tables
from bakeoff.adapters.query_record import read_query_file
from bakeoff.adapters.run_results_files import read_recorded_cells
from bakeoff.application.decision_tables import build_cell_reports
from bakeoff.domain.decision_tables import CellReport
from bakeoff.domain.significance import SignificanceSettings
from bakeoff.entrypoints.compose import Composition


def register_report_commands(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    report = subcommands.add_parser("report", help="build the tables the results are read from")
    actions = report.add_subparsers(dest="action", required=True)

    tables = actions.add_parser("tables", help="decide every cell of one or more reported runs")
    tables.add_argument(
        "--run-directory",
        dest="run_directories",
        type=Path,
        action="append",
        required=True,
        help=(
            "a committed run; repeat it for runs that cover other cells. Runs sharing a cell must "
            "share their manifest's held-constant settings"
        ),
    )
    tables.add_argument("--queries", type=Path, required=True, help="the ground-truth JSONL file")
    tables.add_argument("--output", type=Path, required=True, help="the Markdown file to write")
    tables.set_defaults(run=_tables)


def _tables(composition: Composition, arguments: argparse.Namespace) -> int:
    run_directories: list[Path] = arguments.run_directories
    recorded_cells = [
        cell for directory in run_directories for cell in read_recorded_cells(directory)
    ]
    reports = build_cell_reports(
        recorded_cells, read_query_file(arguments.queries), composition.protocol
    )
    markdown = render_decision_tables(
        reports,
        [directory.name for directory in run_directories],
        SignificanceSettings.from_protocol(composition.protocol),
    )
    arguments.output.write_text(markdown, encoding="utf-8", newline="\n")
    for report in reports:
        decision = report.decision
        verdict = decision.winning_arm_id or f"tied {', '.join(decision.tied_arm_ids)}"
        power = (
            f"  underpowered, {_minimum_detectable_difference_summary(report)}"
            if report.is_underpowered
            else ""
        )
        shortcut = "  shortcut-solvable" if report.is_shortcut_solvable else ""
        print(f"{report.evidence.cell_id}  {verdict}{power}{shortcut}")
    print(f"written: {arguments.output}")
    return 0


def _minimum_detectable_difference_summary(report: CellReport) -> str:
    difference = report.minimum_detectable_difference
    if difference is None:
        return f"MDD not estimable (no spread across {report.reporting_seed_count} seeds)"
    return f"MDD {difference:.3f}"
