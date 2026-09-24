"""`bakeoff run controls`: mode E for C1 and C2, which reach a verdict with no generator.

The same cells, the same cases (`--cases-per-cell`, `--query-classes`) and the same verdict and
per-case tables as `run verdicts` (`control_run`), so a control can sit beside the arms of its
cell: runs whose manifests hold the same settings constant may share a cell. It takes no
generator, no tokeniser and no selection, because a control reads no prompt and has no ranked
list to select on, and it runs on the CPU in seconds rather than beside a served model.

Before the closing line, one line per control and cell says what preparing it found: C1's
shortcut check, run and reported rather than assumed to pass (BUILD-PLAN phase 5), and C2's count
of alerts, so a floor that fired on nothing is read as one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bakeoff.adapters.parquet_result_sink import ParquetResultSink
from bakeoff.adapters.query_split_file import read_query_split
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.application.control_run import ControlRun, ControlRunDependencies
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.verdict_scoring import CaseScorer
from bakeoff.entrypoints.compose import Composition, control_dependencies
from bakeoff.entrypoints.corpus_commands import (
    add_rung_arguments,
    add_shared_arguments,
    add_store_arguments,
    plan_corpus_work,
    stored_slices,
)
from bakeoff.entrypoints.run_outputs import run_manifest_of, runs_root_of
from bakeoff.entrypoints.verdict_commands import add_case_arguments, narrow_query_classes


def register_control_command(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    controls = actions.add_parser(
        "controls", help="mode E for C1 and C2: verdicts on the same cases, with no generator"
    )
    add_shared_arguments(controls)
    add_store_arguments(controls)
    add_rung_arguments(controls)
    controls.add_argument(
        "--plan", type=Path, required=True, help="a plan naming controls, one configuration each"
    )
    controls.add_argument("--split", type=Path, required=True, help="the split file")
    add_case_arguments(controls)
    controls.add_argument("--runs-root", type=Path, default=None, help="default: <data-root>/runs")
    controls.set_defaults(run=_controls)


def _controls(composition: Composition, arguments: argparse.Namespace) -> int:
    planned = read_sweep_plan(arguments.plan)
    corpus = plan_corpus_work(composition, arguments)
    if corpus.options.corpus_id != planned.corpus_id:
        raise InvalidConfigurationError(
            f"the plan is for {planned.corpus_id} and --corpus names {corpus.options.corpus_id}"
        )
    if not corpus.queries:
        raise InvalidConfigurationError("run controls needs --queries")
    plan = narrow_query_classes(planned, arguments.query_classes)
    manifest = run_manifest_of(composition, plan)
    runs_root = runs_root_of(arguments)
    run = ControlRun(
        ControlRunDependencies(
            controls=control_dependencies(composition, corpus.store),
            scorer=CaseScorer(),
            sink=ParquetResultSink(runs_root, manifest),
            split=read_query_split(arguments.split),
            queries=corpus.queries,
            slice_by_rung_size={
                corpus_slice.rung_size: corpus_slice for corpus_slice in stored_slices(corpus)
            },
            reference_run=composition.reference_run,
            cases_per_cell=arguments.cases_per_cell,
        )
    )
    outcome = run.run(plan)
    for finding in outcome.findings:
        print(f"{finding.arm_cell_id}: {finding.finding}")
    print(
        f"{manifest.run_id}: {outcome.scored_cell_count} control-cells scored on "
        f"{outcome.case_count} cases"
    )
    return 0
