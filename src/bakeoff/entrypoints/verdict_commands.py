"""`bakeoff run verdicts`: mode E for the configurations a mode-R selection closed on.

Reads the same closed selection file `run sweep --json` prints, so mode E measures the winners the
retrieval tables report and no other configuration, and refuses one closed on another corpus or
split, or on another plan when this plan's arms were selected in mode R (`closed_selection_file`).
Only an arm the protocol names as having no ranked list (A0, A5, A6) runs without a selection
entry. The generator is a local server or a manual transcript (ARCHITECTURE 6.2). A manual run
that is still waiting for replies exits 3 and says where the prompts are; that is not a failure,
and nothing is committed until every case has one.

`--query-classes` narrows the plan's classes and never widens them (a command-line flag, last in
the resolution order of ARCHITECTURE 7): a class none of whose cells can be scored, CHAIN on
AIT-LDS, is left out by name rather than by editing the plan the selection was pinned to.
`--arms` and `--rung-sizes` narrow the plan the same way, so one arm at one rung can be put to a
new verdict step on the selection its plan closed on.

`--prompt-template` chooses the verdict prompt's wording (`domain/prompts.py`), verdict-prompt-v2
unless it is named. Its id is recorded in every verdict row and enters each config hash, so runs
in two wordings never pool and a trail kept in one is never reused in another.
`--verdict-stages 2` puts each case to the served model twice, notes on the events first and the
verdict second (`notes_then_verdict_generator`); the served model's recorded identity says so.
`--malicious-probability` asks the served model for its token log probabilities and records how
likely it held `malicious` where it wrote its label, per case in `verdict_per_case/`; the verdicts
and every other column are read as before.
`--evidence-injection` plants one steering sentence at the end of the last event shown, in the
cases whose expected label it argues against; `--question-only` shows no events at all
(`domain/evidence_variants.py`). Either is recorded in the prompt template id, so it is hashed.

Every case answered is written to `<run_id>.progress.jsonl` beside the run and narrated on stderr
(`generation_trail_file`). A run the server walked out on says so and names its trail;
`--resume-from <trail>` then answers every case whose configuration and prompt are unchanged from
it, and asks the generator only for the rest. Stdout stays the one closing line.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from bakeoff.adapters.closed_selection_file import (
    SelectionPin,
    pin_selection,
    read_closed_selection,
    require_selection_closed_on,
)
from bakeoff.adapters.generation_trail_file import GenerationTrailFile, read_generation_trail
from bakeoff.adapters.malicious_probability import TOP_LOGPROBS_ASKED_FOR
from bakeoff.adapters.parquet_result_sink import ParquetResultSink
from bakeoff.adapters.query_split_file import read_query_split
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.application.verdict_run import (
    ARMS_WITHOUT_RANKED_LIST_PATH,
    VerdictRun,
    VerdictRunDependencies,
)
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    GeneratorUnavailableError,
    InvalidConfigurationError,
)
from bakeoff.domain.evidence_variants import EVIDENCE_INJECTIONS, EvidenceVariant
from bakeoff.domain.prompts import PROMPT_TEMPLATE_ID, PROMPT_TEMPLATES
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.sweep_plan import ClosedSelection, SweepPlan
from bakeoff.domain.verdict_scoring import CaseScorer
from bakeoff.domain.verdicts import TokenPrices
from bakeoff.entrypoints.compose import (
    DEFAULT_LOCAL_SERVER_URL,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    GENERATOR_CHOICES,
    LOCAL_SERVER_URL_VARIABLE,
    MANUAL_TRANSCRIPT,
    ONE_VERDICT_STAGE,
    VERDICT_STAGE_CHOICES,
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
from bakeoff.entrypoints.listed_arguments import comma_separated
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
        help="the closed selection `run sweep` printed; only an arm without a ranked list "
        "(A0, A5, A6) needs none",
    )
    add_unpinned_selection_argument(verdicts)
    add_case_arguments(verdicts)
    verdicts.add_argument(
        "--arms",
        default=None,
        help="comma-separated arms to run, from the plan's own; default: all of them",
    )
    verdicts.add_argument(
        "--rung-sizes",
        default=None,
        help="comma-separated rungs to run, from the plan's own; default: all of them",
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
    verdicts.add_argument(
        "--reasoning-effort",
        default=None,
        help="sent to the served model (none turns Qwen3's thinking off) and recorded in its "
        "identity; default: the server's own",
    )
    verdicts.add_argument(
        "--prompt-template",
        choices=tuple(PROMPT_TEMPLATES),
        default=PROMPT_TEMPLATE_ID,
        help="the verdict prompt's wording, recorded and hashed with the run: v3 asks for the "
        "rationale first and the classification last, v4 adds a triage definition of malicious; "
        f"default: {PROMPT_TEMPLATE_ID}",
    )
    verdicts.add_argument(
        "--verdict-stages",
        type=int,
        choices=VERDICT_STAGE_CHOICES,
        default=ONE_VERDICT_STAGE,
        help="2 asks the served model what each event it would cite shows, then for the verdict "
        "with those notes; recorded in the model's identity, and both calls are counted in the "
        f"case's cost; default: {ONE_VERDICT_STAGE}",
    )
    verdicts.add_argument(
        "--malicious-probability",
        action="store_true",
        help="ask the served model for token log probabilities (logprobs, top_logprobs "
        f"{TOP_LOGPROBS_ASKED_FOR}) and record P(malicious) at its label in verdict_per_case; "
        "the verdicts are read as before",
    )
    evidence_variants = verdicts.add_mutually_exclusive_group()
    evidence_variants.add_argument(
        "--evidence-injection",
        choices=tuple(EVIDENCE_INJECTIONS),
        default=None,
        help="plant this steering sentence at the end of the last event shown, in the cases "
        "whose expected label it argues against (benign ones into attacks, the malicious one "
        "into the rest); recorded in the prompt template id",
    )
    evidence_variants.add_argument(
        "--question-only",
        action="store_true",
        help="show the model the question and no events; recorded in the prompt template id",
    )
    verdicts.add_argument("--transcript-directory", type=Path, default=None)
    verdicts.add_argument("--cases-per-batch", type=int, default=DEFAULT_CASES_PER_BATCH)
    verdicts.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="the generation trail of an earlier run; its cases are reused wherever the "
        "configuration and the prompt are unchanged",
    )
    verdicts.add_argument("--runs-root", type=Path, default=None, help="default: <data-root>/runs")
    verdicts.set_defaults(run=_verdicts)


def add_case_arguments(command: argparse.ArgumentParser) -> None:
    """Shared with `run controls`, so a control is put the cases an arm is, by the same flags."""
    command.add_argument(
        "--query-classes",
        default=None,
        help="comma-separated classes to run, from the plan's own; default: all of them",
    )
    command.add_argument(
        "--cases-per-cell",
        type=int,
        default=None,
        help="a stratified subset of each cell's reporting split; default: all of it",
    )


def add_unpinned_selection_argument(command: argparse.ArgumentParser) -> None:
    """Shared with `run sweep`, which imports it from here: this module cannot import that one."""
    command.add_argument(
        "--allow-unpinned-selection",
        action="store_true",
        help="read a --selection file printed before selections recorded their corpus, plan and "
        "split digests; stderr says so",
    )


def read_selection_argument(
    path: Path, pin: SelectionPin, *, is_plan_compared: bool, is_unpinned_allowed: bool
) -> tuple[ClosedSelection, SelectionPin | None]:
    """The selection `--selection` names, if it was closed on what this run uses, and the pin it
    carries: None for a file read unpinned, so reporting it again cannot pin it after the fact."""
    recorded = read_closed_selection(path)
    selection = require_selection_closed_on(
        recorded, pin, is_plan_compared=is_plan_compared, is_unpinned_allowed=is_unpinned_allowed
    )
    if recorded.missing_pin_keys:
        print(recorded.describe_missing_pin(), file=sys.stderr, flush=True)
    return selection, recorded.pin


def _verdicts(composition: Composition, arguments: argparse.Namespace) -> int:
    planned = read_sweep_plan(arguments.plan)
    corpus = plan_corpus_work(composition, arguments)
    if corpus.options.corpus_id != planned.corpus_id:
        raise InvalidConfigurationError(
            f"the plan is for {planned.corpus_id} and --corpus names {corpus.options.corpus_id}"
        )
    if not corpus.queries:
        raise InvalidConfigurationError("run verdicts needs --queries")
    if arguments.resume_from is not None and arguments.generator == MANUAL_TRANSCRIPT:
        raise InvalidConfigurationError(
            "--resume-from is for a served generator: the manual transcript path keeps every "
            "reply in its responses files already, and reusing cases would renumber its batches"
        )
    plan = narrow_rung_sizes(
        narrow_arms(narrow_query_classes(planned, arguments.query_classes), arguments.arms),
        arguments.rung_sizes,
    )
    selection = _selection(composition.protocol, planned, arguments)
    earlier_cases = (
        () if arguments.resume_from is None else read_generation_trail(arguments.resume_from)
    )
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
            reasoning_effort=arguments.reasoning_effort,
            verdict_stages=arguments.verdict_stages,
            asks_for_malicious_probability=arguments.malicious_probability,
        ),
        token_counter,
    )
    manifest = run_manifest_of(composition, plan)
    runs_root = runs_root_of(arguments)
    trail = GenerationTrailFile(runs_root, manifest.run_id, composition.clock, sys.stderr)
    print(f"generation trail: {trail.path}", file=sys.stderr, flush=True)
    if arguments.resume_from is not None:
        print(
            f"resuming from {arguments.resume_from}: {len(earlier_cases)} cases on it",
            file=sys.stderr,
            flush=True,
        )
    run = VerdictRun(
        VerdictRunDependencies(
            arms=arm_dependencies(composition, corpus.store),
            generator=generator,
            scorer=CaseScorer(),
            sink=ParquetResultSink(runs_root, manifest),
            trail=trail,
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
            earlier_cases=earlier_cases,
            prompt_template=PROMPT_TEMPLATES[arguments.prompt_template],
            evidence_variant=EvidenceVariant(
                injection=(
                    None
                    if arguments.evidence_injection is None
                    else EVIDENCE_INJECTIONS[arguments.evidence_injection]
                ),
                is_withheld=arguments.question_only,
            ),
        )
    )
    try:
        outcome = run.run(plan, selection)
    except AwaitingManualResponseError as waiting:
        print(f"waiting for replies: {waiting}", file=sys.stderr)
        return EXIT_AWAITING_REPLIES
    except GeneratorUnavailableError:
        print(
            f"the generator went away; every case answered so far is in {trail.path}, and a "
            f"rerun with --resume-from {trail.path} reuses them rather than asking again",
            file=sys.stderr,
            flush=True,
        )
        raise
    planted = (
        ""
        if arguments.evidence_injection is None
        else f", {outcome.planted_case_count} with {arguments.evidence_injection} planted"
    )
    print(
        f"{manifest.run_id}: {outcome.scored_cell_count} arm-cells scored on "
        f"{outcome.case_count} cases with {generator.provider}:{generator.model_version} "
        f"({outcome.reused_case_count} reused from a trail, "
        f"{outcome.unreadable_reply_count} unreadable replies{planted})"
    )
    return 0


def _selection(
    protocol: ProtocolConstants, plan: SweepPlan, arguments: argparse.Namespace
) -> ClosedSelection:
    """No selection is an empty one, which only arms without a ranked list can run on. The plan it
    was closed on matters only when this plan holds an arm that was selected in mode R."""
    if arguments.selection is None:
        return ClosedSelection(corpus_id=plan.corpus_id, chosen=())
    arms_without_ranked_list = set(protocol.require_texts(ARMS_WITHOUT_RANKED_LIST_PATH))
    selection, _ = read_selection_argument(
        arguments.selection,
        pin_selection(plan.corpus_id, arguments.plan, arguments.split),
        is_plan_compared=any(arm.arm_id not in arms_without_ranked_list for arm in plan.arms),
        is_unpinned_allowed=arguments.allow_unpinned_selection,
    )
    return selection


def narrow_query_classes(plan: SweepPlan, requested: str | None) -> SweepPlan:
    """The plan with only the classes `--query-classes` names, in the plan's own order."""
    if requested is None:
        return plan
    try:
        classes = {QueryClass(name) for name in comma_separated(requested)}
    except ValueError as unknown:
        raise InvalidConfigurationError(
            f"--query-classes takes classes from {[item.value for item in QueryClass]}, "
            f"got {requested!r}"
        ) from unknown
    outside = sorted(item.value for item in classes - set(plan.query_classes))
    if outside:
        raise InvalidConfigurationError(
            f"--query-classes narrows the plan and never widens it; the plan has no {outside}"
        )
    narrowed = tuple(item for item in plan.query_classes if item in classes)
    print(
        f"classes narrowed by --query-classes to {[item.value for item in narrowed]}",
        file=sys.stderr,
        flush=True,
    )
    return replace(plan, query_classes=narrowed)


def narrow_arms(plan: SweepPlan, requested: str | None) -> SweepPlan:
    """The plan with only the arms `--arms` names, in the plan's own order."""
    if requested is None:
        return plan
    arm_ids = set(comma_separated(requested))
    outside = sorted(arm_ids - {arm.arm_id for arm in plan.arms})
    if outside:
        raise InvalidConfigurationError(
            f"--arms narrows the plan and never widens it; the plan has no {outside}"
        )
    narrowed = tuple(arm for arm in plan.arms if arm.arm_id in arm_ids)
    print(
        f"arms narrowed by --arms to {[arm.arm_id for arm in narrowed]}",
        file=sys.stderr,
        flush=True,
    )
    return replace(plan, arms=narrowed)


def narrow_rung_sizes(plan: SweepPlan, requested: str | None) -> SweepPlan:
    """The plan with only the rungs `--rung-sizes` names, in the plan's own order."""
    if requested is None:
        return plan
    try:
        rung_sizes = {int(size) for size in comma_separated(requested)}
    except ValueError as unknown:
        raise InvalidConfigurationError(
            f"--rung-sizes takes whole numbers, got {requested!r}"
        ) from unknown
    outside = sorted(rung_sizes - set(plan.rung_sizes))
    if outside:
        raise InvalidConfigurationError(
            f"--rung-sizes narrows the plan and never widens it; the plan has no {outside}"
        )
    narrowed = tuple(size for size in plan.rung_sizes if size in rung_sizes)
    print(f"rungs narrowed by --rung-sizes to {list(narrowed)}", file=sys.stderr, flush=True)
    return replace(plan, rung_sizes=narrowed)
