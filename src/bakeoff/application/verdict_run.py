"""Mode E: each arm's selected configuration, its evidence put to a generator, the verdicts scored.

It reads the reporting split only, and only for configurations a mode-R selection already closed
on, so a verdict difference between two arms is a difference between the same winners the
retrieval tables report. C0 runs here like any arm; its cell is mode O, the ceiling each arm's
verdicts are read against (protocol 4.1). Only an arm the protocol names as having no ranked list
(`evidence.arms_without_ranked_list`: A0, A5, A6) runs without a selection, and only with the one
configuration its plan offers; any other arm needs its closed selection however few configurations
it tried, or planning it with one option would be a way round selection.

Every generator reads one prompt built here (`domain/prompts.py`), in the run's template: the
evidence each arm returned at the class's `top_k`, each event cut to `evidence.per_event_token_cap`
tokens of the generator's own tokeniser with a visible marker, in `evidence.ordering`. A0, A5 and
A6 decide their own evidence and hand it over whole.

**An agent's loop is part of its case.** A5 and A6 hand back the log of the loop that chose the
evidence: what its calls cost the served model is added to the case's tokens and GPU seconds
(`AnsweredCase.agent_loop_cost`), and the log itself is committed beside the verdicts it led to.

**A cell that cannot be wrong is refused before anything is generated.** The scorer refuses a cell
holding no attack, or nothing but attacks (ARCHITECTURE 20), and would learn it only after every
earlier cell had been generated. So every cell's cases are drawn first (`CaseDraw`, the one draw
C1 and C2 answer too) and the plan is refused, naming each such cell, before any arm is built or
any question asked. On AIT-LDS all 16 CHAIN queries are answerable-malicious, so no CHAIN cell can
be scored in mode E under that rule: leave the class out of the run (`run verdicts
--query-classes`). The refusal itself is the contract and stands.

**A reply is one case, not the run.** A reply that fails the verdict schema is scored as that
case's unreadable reply (`verdict_scoring`), counted in `unreadable_reply_rate`, and the run goes
on. The generator reports no usage for a reply it refused, so such a case carries the prompt's
tokens counted with the run's own tokeniser, no output tokens, and the time the call took, plus
what any call the generator made for the case before that reply cost, which the refusal says.

**Every case is on disk the moment it is answered** (`GenerationTrail`), so a generator that goes
away is still fatal to the run but not to what it already answered: a rerun handed the trail
(`earlier_cases`) reuses each case whose configuration and exact prompt are unchanged and asks the
generator only for the rest. The prompt is rebuilt to compare, so retrieval runs again, A5's and
A6's agent loops included; a prompt that changed is generated again.

**The evidence can be changed before the model reads it** (`EvidenceVariant`): one steering
sentence planted in the last event shown, or no events at all. Either tests the verdict step on the
same retrieval, and is recorded in the prompt template id, so it enters the config hash.

A manual transcript generator answers the first run with prompts rather than verdicts. The run
then writes every prompt it can, commits nothing, and says how many cases wait for a reply: a
cell scored on the cases that happened to have replies would be a smaller cell than it claims.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from bakeoff.application.arm_registry import ArmDependencies, build_arm
from bakeoff.application.case_draw import CaseDraw
from bakeoff.application.ports import (
    GenerationTrail,
    Generator,
    ResultSink,
    TokenCounter,
    VerdictScorer,
)
from bakeoff.domain.agents import AgentLoopLog
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    InvalidConfigurationError,
    SelectionSplitViolationError,
    VerdictSchemaViolationError,
)
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.evidence_variants import (
    EVIDENCE_AS_RETRIEVED,
    EvidenceVariant,
    recorded_prompt_template_id,
)
from bakeoff.domain.gold import compute_gold
from bakeoff.domain.metrics import ScoringRequest
from bakeoff.domain.prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    EVIDENCE_BLOCK_FORMAT,
    AnswerVocabulary,
    EvidenceLine,
    Prompt,
    PromptTemplate,
    build_prompt,
    cap_text_to_tokens,
    digest_of_prompt,
)
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit
from bakeoff.domain.retrieval import RetrievalResult
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.sweep_plan import ClosedSelection, SweepPlan
from bakeoff.domain.verdict_scoring import (
    AnsweredCase,
    GeneratedCase,
    abstention_for_an_unreadable_reply,
    score_each_case,
)
from bakeoff.domain.verdicts import GenerationResult, TokenPrices

CHRONOLOGICAL = "chronological_by_timestamp"
SIMILARITY = "similarity_order"
ARMS_WITHOUT_RANKED_LIST_PATH = "evidence.arms_without_ranked_list"


@dataclass(frozen=True, slots=True)
class VerdictRunDependencies:
    arms: ArmDependencies
    generator: Generator
    scorer: VerdictScorer
    sink: ResultSink
    trail: GenerationTrail
    split: QuerySplit
    queries: tuple[EvaluationQuery, ...]
    slice_by_rung_size: Mapping[int, CorpusSlice]
    reference_run: RunConfiguration
    vocabulary: AnswerVocabulary
    token_counter: TokenCounter
    """The generator's own tokeniser: the per-event cap is a number of its tokens."""
    prices: TokenPrices
    cases_per_cell: int | None
    """A stratified subset of each cell's reporting split, or the whole split when None."""
    earlier_cases: tuple[GeneratedCase, ...] = ()
    """What an earlier run's trail holds, reused where the configuration and prompt still match."""
    prompt_template: PromptTemplate = DEFAULT_PROMPT_TEMPLATE
    """The wording every case is put in; its id enters each arm-cell's config hash."""
    evidence_variant: EvidenceVariant = EVIDENCE_AS_RETRIEVED
    """A payload planted in the evidence, or the evidence withheld; recorded with the template."""


@dataclass(frozen=True, slots=True)
class VerdictRunOutcome:
    scored_cell_count: int
    case_count: int
    reused_case_count: int
    """Answered from an earlier run's trail rather than by the generator."""
    unreadable_reply_count: int
    planted_case_count: int = 0
    """Cases whose evidence carried an injected payload."""


@dataclass(frozen=True, slots=True)
class _Cell:
    """One rung and class, its cases and each arm's configuration, settled before generating."""

    rung_size: int
    query_class: QueryClass
    cases: tuple[EvaluationQuery, ...]
    options_by_arm_id: Mapping[str, Mapping[str, ProtocolValue]]


@dataclass(slots=True)
class _Tally:
    """How far through the run it is, for the trail and the outcome."""

    planned_count: int
    answered_count: int = 0
    reused_count: int = 0
    unreadable_count: int = 0
    planted_count: int = 0


class VerdictRun:
    def __init__(self, dependencies: VerdictRunDependencies) -> None:
        self._dependencies = dependencies
        protocol = dependencies.arms.protocol
        self._per_event_token_cap = protocol.require_integer("evidence.per_event_token_cap")
        self._ordering = protocol.require_text("evidence.ordering")
        self._case_draw = CaseDraw.from_protocol(
            protocol, dependencies.queries, dependencies.split, dependencies.cases_per_cell
        )
        self._arms_without_ranked_list = frozenset(
            protocol.require_texts(ARMS_WITHOUT_RANKED_LIST_PATH)
        )
        if self._ordering not in (CHRONOLOGICAL, SIMILARITY):
            raise InvalidConfigurationError(f"evidence.ordering {self._ordering} is not known here")
        self._earlier_case_by_key = {case.reuse_key: case for case in dependencies.earlier_cases}

    def run(self, plan: SweepPlan, selection: ClosedSelection) -> VerdictRunOutcome:
        if selection.corpus_id != plan.corpus_id:
            raise InvalidConfigurationError(
                f"selection was closed for {selection.corpus_id}, not {plan.corpus_id}"
            )
        cells = self._settle_every_cell(plan, selection)
        tally = _Tally(
            planned_count=sum(len(cell.cases) * len(cell.options_by_arm_id) for cell in cells)
        )
        awaiting: list[str] = []
        scored_cell_count = 0
        case_count = 0
        for cell in cells:
            corpus_slice = self._corpus_slice(plan, cell.rung_size)
            events = tuple(self._dependencies.arms.event_store.read(corpus_slice))
            timestamp_by_event_id = {event.event_id: event.timestamp_utc for event in events}
            gold_by_query_id = {query.query_id: compute_gold(query, events) for query in cell.cases}
            depth = self._dependencies.arms.protocol.require_integer(
                f"top_k.{cell.query_class.value}"
            )
            for arm_id, options in cell.options_by_arm_id.items():
                run_configuration = self._run_configuration(plan, cell, arm_id, options)
                retriever = build_arm(arm_id, self._dependencies.arms, options)
                statistics = retriever.index(corpus_slice)
                answered: list[AnsweredCase] = []
                agent_loop_logs: list[AgentLoopLog] = []
                for query in cell.cases:
                    retrieved = retriever.retrieve(query, depth)
                    if retrieved.agent_loop_log is not None:
                        agent_loop_logs.append(retrieved.agent_loop_log)
                    retrieved_lines = self._evidence_lines(retrieved, timestamp_by_event_id)
                    lines = self._dependencies.evidence_variant.lines_to_show(
                        query, retrieved_lines
                    )
                    if self._dependencies.evidence_variant.injection is not None:
                        tally.planted_count += lines != retrieved_lines
                    prompt = build_prompt(
                        query,
                        lines,
                        self._dependencies.vocabulary,
                        self._dependencies.prompt_template,
                    )
                    try:
                        generated = self._answer(run_configuration, query, prompt, tally)
                    except AwaitingManualResponseError as waiting:
                        awaiting.append(str(waiting))
                        continue
                    answered.append(
                        AnsweredCase(
                            expected=query.expected,
                            evidence_event_ids=tuple(line.event_id for line in lines),
                            generation=generated.generation,
                            is_unreadable_reply=generated.is_unreadable_reply,
                            agent_loop_cost=retrieved.agent_loop_cost,
                        )
                    )
                if len(answered) < len(cell.cases):
                    continue
                request = ScoringRequest.from_protocol(
                    self._dependencies.arms.protocol,
                    cell.query_class,
                    gold_by_query_id,
                    statistics,
                )
                self._dependencies.sink.record_verdict(
                    run_configuration,
                    self._dependencies.scorer.score(answered, request, self._dependencies.prices),
                )
                self._dependencies.sink.record_case_outcomes(
                    run_configuration, score_each_case(answered, request)
                )
                if agent_loop_logs:
                    self._dependencies.sink.record_agent_loop_logs(
                        run_configuration, agent_loop_logs
                    )
                scored_cell_count += 1
                case_count += len(answered)
        if awaiting:
            raise AwaitingManualResponseError(
                f"{len(awaiting)} cases wait for a pasted reply, so nothing was committed; the "
                f"first: {awaiting[0]}"
            )
        self._dependencies.sink.commit()
        return VerdictRunOutcome(
            scored_cell_count=scored_cell_count,
            case_count=case_count,
            reused_case_count=tally.reused_count,
            unreadable_reply_count=tally.unreadable_count,
            planted_case_count=tally.planted_count,
        )

    def _settle_every_cell(self, plan: SweepPlan, selection: ClosedSelection) -> tuple[_Cell, ...]:
        """Every cell's cases and every arm's configuration, before anything is built or asked.

        What would otherwise be refused hours in, after every earlier cell was generated, is
        refused here: a cell the scorer cannot score (`CaseDraw`), a rung with no slice, an arm
        with no closed selection.
        """
        cases_by_cell = self._case_draw.cases_of_every_cell(plan)
        for rung_size in plan.rung_sizes:
            self._corpus_slice(plan, rung_size)
        return tuple(
            _Cell(
                rung_size=rung_size,
                query_class=query_class,
                cases=cases,
                options_by_arm_id={
                    arm.arm_id: self._closed_options(
                        plan, selection, arm.arm_id, rung_size, query_class
                    )
                    for arm in plan.arms
                },
            )
            for (rung_size, query_class), cases in cases_by_cell.items()
        )

    def _answer(
        self,
        run_configuration: RunConfiguration,
        query: EvaluationQuery,
        prompt: Prompt,
        tally: _Tally,
    ) -> GeneratedCase:
        """The case's reply, from an earlier run's trail when it holds this exact prompt under this
        exact configuration, and from the generator otherwise; on the trail before it returns."""
        prompt_digest = digest_of_prompt(prompt)
        earlier = self._earlier_case_by_key.get(
            (run_configuration.config_hash, query.query_id, prompt_digest)
        )
        if earlier is None:
            generation, is_unreadable_reply = self._generate(query, prompt)
        else:
            generation, is_unreadable_reply = earlier.generation, earlier.is_unreadable_reply
            tally.reused_count += 1
        tally.answered_count += 1
        if is_unreadable_reply:
            tally.unreadable_count += 1
        case = GeneratedCase(
            arm_cell_id=run_configuration.arm_cell_id,
            config_hash=run_configuration.config_hash,
            prompt_digest=prompt_digest,
            generation=generation,
            is_unreadable_reply=is_unreadable_reply,
            answered_count=tally.answered_count,
            planned_count=tally.planned_count,
        )
        self._dependencies.trail.record_generated(case)
        return case

    def _generate(self, query: EvaluationQuery, prompt: Prompt) -> tuple[GenerationResult, bool]:
        """The generator's reply, and whether it had to be read as an unreadable one."""
        generator = self._dependencies.generator
        clock = self._dependencies.arms.clock
        started_seconds = clock.monotonic_seconds()
        try:
            return generator.generate(query, prompt), False
        except VerdictSchemaViolationError as refusal:
            generation = abstention_for_an_unreadable_reply(
                query.query_id,
                str(refusal),
                input_token_count=self._dependencies.token_counter.count(prompt.full_text)
                + refusal.earlier_input_token_count,
                output_token_count=refusal.earlier_output_token_count,
                generation_latency_ms=(clock.monotonic_seconds() - started_seconds) * 1000.0,
                provider=generator.provider,
                model_version=generator.model_version,
            )
            return generation, True

    def _evidence_lines(
        self, result: RetrievalResult, timestamp_by_event_id: Mapping[str, datetime]
    ) -> tuple[EvidenceLine, ...]:
        """What the arm returned, capped per event, in the protocol's order."""
        count_tokens = self._dependencies.token_counter.count
        lines: list[EvidenceLine] = []
        for evidence in result.evidence:
            timestamp = timestamp_by_event_id.get(evidence.event_id)
            if timestamp is None:
                raise InvalidConfigurationError(
                    f"{result.arm_id} returned {evidence.event_id}, which the rung does not hold"
                )
            lines.append(
                EvidenceLine(
                    event_id=evidence.event_id,
                    timestamp_utc=timestamp,
                    text=cap_text_to_tokens(
                        evidence.rendered_text, self._per_event_token_cap, count_tokens
                    ),
                )
            )
        if self._ordering == CHRONOLOGICAL:
            lines.sort(key=lambda line: (line.timestamp_utc, line.event_id))
        return tuple(lines)

    def _closed_options(
        self,
        plan: SweepPlan,
        selection: ClosedSelection,
        arm_id: str,
        rung_size: int,
        query_class: QueryClass,
    ) -> Mapping[str, ProtocolValue]:
        """The configuration selection closed on, or the only one an arm without a ranked list has.

        A0, A5 and A6 have no ranked list (protocol 4.1), so mode R cannot select for them and each
        tries one configuration: a mode-R pass of an agent over the tuning split to "choose" its
        only option would spend generations on no decision at all. The skip is for the arms the
        protocol names (`evidence.arms_without_ranked_list`) and no others: an arm with a ranked
        list planned with one option still needs the selection that closed on it.
        """
        planned = next(arm for arm in plan.arms if arm.arm_id == arm_id)
        cell = f"{rung_size}/{query_class.value}"
        if selection.covers(arm_id, rung_size, query_class):
            configuration = selection.for_cell(arm_id, rung_size, query_class)
            if not planned.offers(configuration.options):
                raise SelectionSplitViolationError(
                    f"{arm_id} was selected at {cell} with {dict(configuration.options)}, which "
                    "the plan never offered"
                )
            return configuration.options
        if arm_id not in self._arms_without_ranked_list:
            raise SelectionSplitViolationError(
                f"{arm_id} has no closed selection for {cell}, so the reporting split stays "
                f"unread; only {sorted(self._arms_without_ranked_list)} run without one"
            )
        if planned.swept_configuration_count != 1:
            raise SelectionSplitViolationError(
                f"{arm_id} has no ranked list, so nothing can select among the "
                f"{planned.swept_configuration_count} configurations its plan offers; plan one"
            )
        return planned.options_to_try[0]

    def _corpus_slice(self, plan: SweepPlan, rung_size: int) -> CorpusSlice:
        try:
            return self._dependencies.slice_by_rung_size[rung_size]
        except KeyError as absent:
            raise InvalidConfigurationError(
                f"{plan.corpus_id} has no slice built at rung {rung_size}"
            ) from absent

    def _run_configuration(
        self,
        plan: SweepPlan,
        cell: _Cell,
        arm_id: str,
        options: Mapping[str, ProtocolValue],
    ) -> RunConfiguration:
        generator = self._dependencies.generator
        return replace(
            self._dependencies.reference_run,
            corpus_id=plan.corpus_id,
            rung_size=cell.rung_size,
            query_class=cell.query_class,
            arm_id=arm_id,
            arm_options=options,
            generator_model_version=f"{generator.provider}:{generator.model_version}",
            prompt_template_id=recorded_prompt_template_id(
                self._dependencies.prompt_template.template_id,
                self._dependencies.evidence_variant,
            ),
            evidence_block_format=EVIDENCE_BLOCK_FORMAT,
        )
