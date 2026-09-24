"""`bakeoff run sweep`: select each arm's configuration, then report the ones that were selected.

Two steps at the command line because they are two steps in the protocol. `select` reads the
tuning split and prints what it chose; `--report` reads the reporting split, and only for the
configurations selection already closed on. Running the second without the first is not possible,
which is the point: the reporting split is touched once, by the winner, after selection is closed.
`--selection` reads a closed selection a previous run printed and reports it again, for the same
winners only (`closed_selection_file`).

Every configuration measured, on either split, is written to `<run_id>.progress.jsonl` beside the
run and narrated on stderr as it finishes, so a sweep that dies keeps what it measured. Stdout
stays the selection alone, which `--json` callers parse.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bakeoff import __version__
from bakeoff.adapters.closed_selection_file import read_closed_selection
from bakeoff.adapters.environment import resolve_data_root
from bakeoff.adapters.parquet_result_sink import ParquetResultSink
from bakeoff.adapters.query_split_file import read_query_split
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.adapters.sweep_progress_file import SweepProgressFile
from bakeoff.application.retrieval_sweep import RetrievalSweep, SweepDependencies
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.retrieval_scoring import RankedListScorer
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.sweep_plan import ClosedSelection, SweepPlan
from bakeoff.entrypoints.compose import Composition, arm_dependencies
from bakeoff.entrypoints.corpus_commands import (
    add_rung_arguments,
    add_shared_arguments,
    add_store_arguments,
    plan_corpus_work,
    stored_slices,
)

RUNS_DIRECTORY_NAME = "runs"


def register_sweep_commands(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    run = subcommands.add_parser("run", help="run the mode-R sweep over arm x rung x class")
    actions = run.add_subparsers(dest="action", required=True)

    sweep = actions.add_parser("sweep", help="select on the tuning split, then report")
    add_shared_arguments(sweep)
    add_store_arguments(sweep)
    add_rung_arguments(sweep)
    sweep.add_argument("--plan", type=Path, required=True, help="a sweep plan TOML file")
    sweep.add_argument(
        "--split", type=Path, required=True, help="the split file drawn by `gold split`"
    )
    sweep.add_argument(
        "--report",
        action="store_true",
        help="after selecting, measure the chosen configurations on the reporting split and "
        "write the results table",
    )
    sweep.add_argument(
        "--selection",
        type=Path,
        default=None,
        help="report the closed selection a previous `--json` run printed, instead of selecting "
        "again; needs --report",
    )
    sweep.add_argument("--runs-root", type=Path, default=None, help="default: <data-root>/runs")
    sweep.add_argument("--json", action="store_true", help="emit machine-readable output")
    sweep.set_defaults(run=_sweep)


def _sweep(composition: Composition, arguments: argparse.Namespace) -> int:
    plan = read_sweep_plan(arguments.plan)
    if arguments.selection is not None and not arguments.report:
        raise InvalidConfigurationError(
            "--selection reports a closed selection again, so it needs --report; to select, "
            "leave it out"
        )
    corpus = plan_corpus_work(composition, arguments)
    if corpus.options.corpus_id != plan.corpus_id:
        raise InvalidConfigurationError(
            f"the plan sweeps {plan.corpus_id} and --corpus names {corpus.options.corpus_id}"
        )
    if not corpus.queries:
        raise InvalidConfigurationError(
            "run sweep needs --queries; a sweep with no ground truth measures nothing"
        )

    manifest = _run_manifest(composition, plan)
    runs_root = _runs_root(arguments)
    progress = SweepProgressFile(runs_root, manifest.run_id, composition.clock, sys.stderr)
    print(f"progress trail: {progress.path}", file=sys.stderr, flush=True)
    sweep = RetrievalSweep(
        SweepDependencies(
            arms=arm_dependencies(composition, corpus.store),
            scorer=RankedListScorer(),
            sink=ParquetResultSink(runs_root, manifest),
            progress=progress,
            split=read_query_split(arguments.split),
            queries=corpus.queries,
            slice_by_rung_size={
                corpus_slice.rung_size: corpus_slice for corpus_slice in stored_slices(corpus)
            },
            reference_run=composition.reference_run,
        )
    )

    selection = (
        sweep.select(plan)
        if arguments.selection is None
        else read_closed_selection(arguments.selection, plan.corpus_id)
    )
    if arguments.report:
        sweep.report(plan, selection)
    _print_selection(selection, plan, reported=arguments.report, as_json=arguments.json)
    return 0


def _runs_root(arguments: argparse.Namespace) -> Path:
    runs_root: Path = arguments.runs_root or (
        resolve_data_root(arguments.data_root) / RUNS_DIRECTORY_NAME
    )
    runs_root.mkdir(exist_ok=True)
    return runs_root


def _run_manifest(composition: Composition, plan: SweepPlan) -> RunManifest:
    started_at_utc = composition.clock.now_utc()
    reference = composition.reference_run
    return RunManifest(
        run_id=started_at_utc.strftime("run-%Y%m%dT%H%M%SZ"),
        config_hash=reference.config_hash,
        protocol_version=composition.protocol.version,
        corpus_manifest_hash=reference.corpus_manifest_hash,
        code_revision=__version__,
        lockfile_hash=reference.lockfile_hash,
        hardware_profile=reference.hardware_profile,
        started_at_utc=started_at_utc,
        swept_configuration_count_by_arm_id=plan.swept_configuration_count_by_arm_id,
    )


def _print_selection(
    selection: ClosedSelection, plan: SweepPlan, *, reported: bool, as_json: bool
) -> None:
    chosen = [
        {
            "arm_id": configuration.arm_id,
            "rung_size": configuration.rung_size,
            "query_class": configuration.query_class.value,
            "options": dict(configuration.options),
            "selection_metric": configuration.selection_metric,
            "selection_score": configuration.selection_score,
            "swept_configuration_count": configuration.swept_configuration_count,
        }
        for configuration in selection.chosen
    ]
    if as_json:
        print(json.dumps({"reported": reported, "selected": chosen}, indent=2, sort_keys=True))
        return

    print(f"{plan.corpus_id}: selected on the tuning split")
    for configuration in chosen:
        print(
            f"  {configuration['query_class']}/{configuration['rung_size']} "
            f"{configuration['arm_id']}  {configuration['selection_metric']}="
            f"{configuration['selection_score']:.4f}  "
            f"of {configuration['swept_configuration_count']} tried  "
            f"{configuration['options']}"
        )
    print(
        "reported on the reporting split"
        if reported
        else "not reported; pass --report once selection is what you want"
    )
