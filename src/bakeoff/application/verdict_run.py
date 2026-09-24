"""Mode E: each arm's selected configuration, its evidence put to a generator, the verdicts scored.

It reads the reporting split only, and only for configurations a mode-R selection already closed
on, so a verdict difference between two arms is a difference between the same winners the
retrieval tables report. C0 runs here like any arm; its cell is mode O, the ceiling each arm's
verdicts are read against (protocol 4.1).

Every generator reads one prompt built here (`domain/prompts.py`): the evidence each arm returned
at the class's `top_k`, each event cut to `evidence.per_event_token_cap` tokens of the generator's
own tokeniser with a visible marker, in `evidence.ordering`. A0, A5 and A6 decide their own
evidence and hand it over whole.

A manual transcript generator answers the first run with prompts rather than verdicts. The run
then writes every prompt it can, commits nothing, and says how many cases wait for a reply: a
cell scored on the cases that happened to have replies would be a smaller cell than it claims.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from bakeoff.application.arm_registry import ArmDependencies, build_arm
from bakeoff.application.ports import Generator, ResultSink, TokenCounter, VerdictScorer
from bakeoff.domain.case_sampling import draw_stratified_cases
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    InvalidConfigurationError,
    SelectionSplitViolationError,
)
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.gold import compute_gold
from bakeoff.domain.metrics import ScoringRequest
from bakeoff.domain.prompts import (
    EVIDENCE_BLOCK_FORMAT,
    PROMPT_TEMPLATE_ID,
    AnswerVocabulary,
    EvidenceLine,
    build_prompt,
    cap_text_to_tokens,
)
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.retrieval import RetrievalResult
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.sweep_plan import ClosedSelection, SweepPlan
from bakeoff.domain.verdict_scoring import AnsweredCase
from bakeoff.domain.verdicts import TokenPrices

CHRONOLOGICAL = "chronological_by_timestamp"
SIMILARITY = "similarity_order"


@dataclass(frozen=True, slots=True)
class VerdictRunDependencies:
    arms: ArmDependencies
    generator: Generator
    scorer: VerdictScorer
    sink: ResultSink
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


@dataclass(frozen=True, slots=True)
class VerdictRunOutcome:
    scored_cell_count: int
    case_count: int


class VerdictRun:
    def __init__(self, dependencies: VerdictRunDependencies) -> None:
        self._dependencies = dependencies
        protocol = dependencies.arms.protocol
        self._per_event_token_cap = protocol.require_integer("evidence.per_event_token_cap")
        self._ordering = protocol.require_text("evidence.ordering")
        self._case_sample_seed = protocol.require_integer("generator.mode_e_case_sample_seed")
        if self._ordering not in (CHRONOLOGICAL, SIMILARITY):
            raise InvalidConfigurationError(f"evidence.ordering {self._ordering} is not known here")

    def run(self, plan: SweepPlan, selection: ClosedSelection) -> VerdictRunOutcome:
        if selection.corpus_id != plan.corpus_id:
            raise InvalidConfigurationError(
                f"selection was closed for {selection.corpus_id}, not {plan.corpus_id}"
            )
        awaiting: list[str] = []
        scored_cell_count = 0
        case_count = 0
        for rung_size, query_class in plan.cells:
            corpus_slice = self._corpus_slice(plan, rung_size)
            events = tuple(self._dependencies.arms.event_store.read(corpus_slice))
            timestamp_by_event_id = {event.event_id: event.timestamp_utc for event in events}
            cases_to_run = self._cases(plan, rung_size, query_class)
            gold_by_query_id = {
                query.query_id: compute_gold(query, events) for query in cases_to_run
            }
            depth = self._dependencies.arms.protocol.require_integer(f"top_k.{query_class.value}")
            for arm in plan.arms:
                options = self._closed_options(plan, selection, arm.arm_id, rung_size, query_class)
                retriever = build_arm(arm.arm_id, self._dependencies.arms, options)
                statistics = retriever.index(corpus_slice)
                answered: list[AnsweredCase] = []
                for query in cases_to_run:
                    lines = self._evidence_lines(
                        retriever.retrieve(query, depth), timestamp_by_event_id
                    )
                    prompt = build_prompt(query, lines, self._dependencies.vocabulary)
                    try:
                        generation = self._dependencies.generator.generate(query, prompt)
                    except AwaitingManualResponseError as waiting:
                        awaiting.append(str(waiting))
                        continue
                    answered.append(
                        AnsweredCase(
                            expected=query.expected,
                            evidence_event_ids=tuple(line.event_id for line in lines),
                            generation=generation,
                        )
                    )
                if len(answered) < len(cases_to_run):
                    continue
                request = ScoringRequest.from_protocol(
                    self._dependencies.arms.protocol, query_class, gold_by_query_id, statistics
                )
                self._dependencies.sink.record_verdict(
                    self._run_configuration(plan, rung_size, query_class, arm.arm_id, options),
                    self._dependencies.scorer.score(answered, request, self._dependencies.prices),
                )
                scored_cell_count += 1
                case_count += len(answered)
        if awaiting:
            raise AwaitingManualResponseError(
                f"{len(awaiting)} cases wait for a pasted reply, so nothing was committed; the "
                f"first: {awaiting[0]}"
            )
        self._dependencies.sink.commit()
        return VerdictRunOutcome(scored_cell_count=scored_cell_count, case_count=case_count)

    def _cases(
        self, plan: SweepPlan, rung_size: int, query_class: QueryClass
    ) -> tuple[EvaluationQuery, ...]:
        """The reporting split of the cell, authored at or below its rung, and subset if asked."""
        reporting = tuple(
            query
            for query in self._dependencies.queries
            if query.corpus_id == plan.corpus_id
            and query.query_class is query_class
            and query.minimum_rung <= rung_size
            and self._dependencies.split.role_of(query) is SplitRole.REPORTING
        )
        if not reporting:
            raise InvalidConfigurationError(
                f"{plan.corpus_id}/{query_class.value}/{rung_size} has no reporting queries"
            )
        if self._dependencies.cases_per_cell is None:
            return tuple(sorted(reporting, key=lambda query: query.query_id))
        return draw_stratified_cases(
            reporting,
            self._dependencies.cases_per_cell,
            seed=self._case_sample_seed,
            draw_name=f"{plan.corpus_id}/{query_class.value}/{rung_size}",
        )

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
        """The configuration selection closed on, or the only one an arm ever tried.

        An arm whose plan offers one configuration has nothing to select, so it needs no entry in
        the selection: A0, A5 and A6 each try one, and a mode-R pass of an agent over the tuning
        split to "choose" its only option would spend generations on no decision at all.
        """
        planned = next(arm for arm in plan.arms if arm.arm_id == arm_id)
        if not selection.covers(arm_id, rung_size, query_class):
            if planned.swept_configuration_count == 1:
                return planned.options_to_try[0]
            raise SelectionSplitViolationError(
                f"{arm_id} has no closed selection for {rung_size}/{query_class.value}, so the "
                "reporting split stays unread"
            )
        configuration = selection.for_cell(arm_id, rung_size, query_class)
        if not planned.offers(configuration.options):
            raise SelectionSplitViolationError(
                f"{arm_id} was selected at {rung_size}/{query_class.value} with "
                f"{dict(configuration.options)}, which the plan never offered"
            )
        return configuration.options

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
        rung_size: int,
        query_class: QueryClass,
        arm_id: str,
        options: Mapping[str, ProtocolValue],
    ) -> RunConfiguration:
        generator = self._dependencies.generator
        return replace(
            self._dependencies.reference_run,
            corpus_id=plan.corpus_id,
            rung_size=rung_size,
            query_class=query_class,
            arm_id=arm_id,
            arm_options=options,
            generator_model_version=f"{generator.provider}:{generator.model_version}",
            prompt_template_id=PROMPT_TEMPLATE_ID,
            evidence_block_format=EVIDENCE_BLOCK_FORMAT,
        )
