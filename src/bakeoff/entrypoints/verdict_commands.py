"""`bakeoff run verdicts`: mode E for the configurations a mode-R selection closed on.

Reads the same closed selection file `run sweep --json` prints, so mode E measures the winners the
retrieval tables report and no other configuration. An arm whose plan offers one configuration
(A0, A5, A6) has nothing to select and needs no selection entry. The generator is a local server
or a manual transcript (ARCHITECTURE 6.2). A manual run that is still waiting for replies exits 3
and says where the prompts are; that is not a failure, and nothing is committed until every case
has one.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from bakeoff.adapters.closed_selection_file import read_closed_selection
from bakeoff.adapters.parquet_result_sink import ParquetResultSink
from bakeoff.adapters.query_split_file import read_query_split
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.application.verdict_run import VerdictRun, VerdictRunDependencies
from bakeoff.domain.errors import AwaitingManualResponseError, InvalidConfigurationError
from bakeoff.domain.sweep_plan import ClosedSelection
from bakeoff.domain.verdict_scoring import CaseScorer
from bakeoff.domain.verdicts import TokenPrices
from bakeoff.entrypoints.compose import (
    DEFAULT_LOCAL_SERVER_URL,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    GENERATOR_CHOICES,
    LOCAL_SERVER_URL_VARIABLE,
    Composition,
    GeneratorChoice,
    arm_dependencies,
    new_generator,
    new_token_counter,
)
from bakeoff.entrypoints.corpus_commands import (
    add_rung_arguments,
    add_shared_arguments,
    add_store_arguments,
    plan_corpus_work,
    stored_slices,
)
from bakeoff.entrypoints.run_outputs import run_manifest_of, runs_root_of

EXIT_AWAITING_REPLIES = 3
DEFAULT_CASES_PER_BATCH = 10


def register_verdict_command(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    verdicts = actions.add_parser(
        "verdicts", help="mode E: put each selected arm's evidence to a generator and score it"
    )
    add_shared_arguments(verdicts)
    add_store_arguments(verdicts)
    add_rung_arguments(verdicts)
    verdicts.add_argument("--plan", type=Path, required=True, help="the plan selection ran on")
    verdicts.add_argument("--split", type=Path, required=True, help="the split file")
    verdicts.add_argument(
        "--selection",
        type=Path,
        default=None,
        help="the closed selection `run sweep` printed; an arm whose plan offers one "
        "configuration needs none",
    )
    verdicts.add_argument("--generator", choices=GENERATOR_CHOICES, required=True)
    verdicts.add_argument(
        "--generator-model",
        required=True,
        help="the model name the local server serves, or the hosted model and date",
    )
    verdicts.add_argument(
        "--tokenizer-model",
        required=True,
        help="the Hugging Face id of the generator's tokeniser; the per-event cap is its tokens",
    )
    verdicts.add_argument(
        "--server-url",
        default=None,
        help=f"default: ${LOCAL_SERVER_URL_VARIABLE}, else {DEFAULT_LOCAL_SERVER_URL}",
    )
    verdicts.add_argument(
        "--request-timeout-seconds", type=float, default=DEFAULT_REQUEST_TIMEOUT_SECONDS
    )
    verdicts.add_argument("--transcript-directory", type=Path, default=None)
    verdicts.add_argument("--cases-per-batch", type=int, default=DEFAULT_CASES_PER_BATCH)
    verdicts.add_argument(
        "--cases-per-cell",
        type=int,
        default=None,
        help="a stratified subset of each cell's reporting split; default: all of it",
    )
    verdicts.add_argument("--runs-root", type=Path, default=None, help="default: <data-root>/runs")
    verdicts.set_defaults(run=_verdicts)


def _verdicts(composition: Composition, arguments: argparse.Namespace) -> int:
    plan = read_sweep_plan(arguments.plan)
    corpus = plan_corpus_work(composition, arguments)
    if corpus.options.corpus_id != plan.corpus_id:
        raise InvalidConfigurationError(
            f"the plan is for {plan.corpus_id} and --corpus names {corpus.options.corpus_id}"
        )
    if not corpus.queries:
        raise InvalidConfigurationError("run verdicts needs --queries")
    token_counter = new_token_counter(arguments.tokenizer_model)
    generator = new_generator(
        composition,
        GeneratorChoice(
            kind=arguments.generator,
            model=arguments.generator_model,
            server_url=arguments.server_url
            or os.environ.get(LOCAL_SERVER_URL_VARIABLE, DEFAULT_LOCAL_SERVER_URL),
            request_timeout_seconds=arguments.request_timeout_seconds,
            transcript_directory=arguments.transcript_directory,
            cases_per_batch=arguments.cases_per_batch,
        ),
        token_counter,
    )
    manifest = run_manifest_of(composition, plan)
    run = VerdictRun(
        VerdictRunDependencies(
            arms=arm_dependencies(composition, corpus.store),
            generator=generator,
            scorer=CaseScorer(),
            sink=ParquetResultSink(runs_root_of(arguments), manifest),
            split=read_query_split(arguments.split),
            queries=corpus.queries,
            slice_by_rung_size={
                corpus_slice.rung_size: corpus_slice for corpus_slice in stored_slices(corpus)
            },
            reference_run=composition.reference_run,
            vocabulary=corpus.loader.answer_vocabulary(corpus.corpus_directory),
            token_counter=token_counter,
            prices=TokenPrices.free(),
            cases_per_cell=arguments.cases_per_cell,
        )
    )
    selection = (
        ClosedSelection(corpus_id=plan.corpus_id, chosen=())
        if arguments.selection is None
        else read_closed_selection(arguments.selection, plan.corpus_id)
    )
    try:
        outcome = run.run(plan, selection)
    except AwaitingManualResponseError as waiting:
        print(f"waiting for replies: {waiting}", file=sys.stderr)
        return EXIT_AWAITING_REPLIES
    print(
        f"{manifest.run_id}: {outcome.scored_cell_count} arm-cells scored on "
        f"{outcome.case_count} cases with {generator.provider}:{generator.model_version}"
    )
    return 0
