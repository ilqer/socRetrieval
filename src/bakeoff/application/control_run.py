"""Mode E for C1 and C2, the two controls that reach a verdict with no generator (ARCHITECTURE 21).

They answer exactly the cases `run verdicts` puts to a generator for the same cell (`CaseDraw`),
and their rows go to the same verdict and per-case tables through the same scorer, so each sits
in a cell beside the arms it is a floor for, measured on the same questions. Nothing is selected:
a control has no ranked list, so its plan offers it one configuration, as a plan offers A0, A5
and A6 theirs.

Each control reads the whole rung before any case, and is told the reporting split it is judged
on so that one that learns from the rung never learns from that. What preparing found — C1's
shortcut check, C2's count of alerts — comes back beside the outcome rather than being kept: the
phase 5 gate is that the check is run and reported, never assumed to pass.

A control reads no prompt, so its verdict row names the control where a generator's model would
stand and says there was no prompt, and what it was shown is the whole rung it read. There is no
trail: a control answers a case in milliseconds, so a rerun pays for nothing twice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from bakeoff.application.case_draw import CaseDraw
from bakeoff.application.control_registry import (
    ControlDependencies,
    build_control,
    is_registered_control,
    registered_control_ids,
)
from bakeoff.application.ports import Detector, ResultSink, VerdictScorer
from bakeoff.domain.errors import (
    InvalidConfigurationError,
    SelectionSplitViolationError,
    UnknownArmError,
)
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.gold import compute_gold
from bakeoff.domain.metrics import ScoringRequest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.query_split import QuerySplit
from bakeoff.domain.retrieval import IndexStatistics
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.sweep_plan import SweepPlan
from bakeoff.domain.verdict_scoring import AnsweredCase, score_each_case
from bakeoff.domain.verdicts import TokenPrices

NO_PROMPT = "no_prompt"
"""Where a generator's verdict row names its prompt template: a control reads no prompt."""

NO_EVIDENCE_BLOCK = "no_evidence_block"
"""Where a generator's row names the evidence block format: a control is shown no block."""


@dataclass(frozen=True, slots=True)
class ControlRunDependencies:
    controls: ControlDependencies
    scorer: VerdictScorer
    sink: ResultSink
    split: QuerySplit
    queries: tuple[EvaluationQuery, ...]
    slice_by_rung_size: Mapping[int, CorpusSlice]
    reference_run: RunConfiguration
    cases_per_cell: int | None
    """The same subset `run verdicts --cases-per-cell` draws, or the whole split when None."""


@dataclass(frozen=True, slots=True)
class ControlFinding:
    """What preparing one control on one cell's rung found (`Detector.preparation_finding`)."""

    arm_cell_id: str
    finding: str


@dataclass(frozen=True, slots=True)
class ControlRunOutcome:
    scored_cell_count: int
    case_count: int
    findings: tuple[ControlFinding, ...]


class ControlRun:
    def __init__(self, dependencies: ControlRunDependencies) -> None:
        self._dependencies = dependencies
        self._protocol = dependencies.controls.protocol
        self._case_draw = CaseDraw.from_protocol(
            self._protocol, dependencies.queries, dependencies.split, dependencies.cases_per_cell
        )

    def run(self, plan: SweepPlan) -> ControlRunOutcome:
        options_by_control_id = self._options_of_every_control(plan)
        cases_by_cell = self._case_draw.cases_of_every_cell(plan)
        slice_by_rung_size = {
            rung_size: self._corpus_slice(plan, rung_size) for rung_size in plan.rung_sizes
        }
        reporting_queries = self._case_draw.reporting_queries_of(plan.corpus_id)
        findings: list[ControlFinding] = []
        case_count = 0
        for (rung_size, query_class), cases in cases_by_cell.items():
            corpus_slice = slice_by_rung_size[rung_size]
            events = tuple(self._dependencies.controls.event_store.read(corpus_slice))
            rung_event_ids = tuple(event.event_id for event in events)
            gold_by_query_id = {query.query_id: compute_gold(query, events) for query in cases}
            for control_id, options in options_by_control_id.items():
                control = build_control(control_id, self._dependencies.controls, options)
                answered, statistics = self._answer(
                    control, corpus_slice, reporting_queries, cases, rung_event_ids
                )
                run_configuration = replace(
                    self._dependencies.reference_run,
                    corpus_id=plan.corpus_id,
                    rung_size=rung_size,
                    query_class=query_class,
                    arm_id=control_id,
                    arm_options=options,
                    generator_model_version=f"{control_id}:{control.model_version}",
                    prompt_template_id=NO_PROMPT,
                    evidence_block_format=NO_EVIDENCE_BLOCK,
                )
                self._record(
                    run_configuration,
                    answered,
                    ScoringRequest.from_protocol(
                        self._protocol, query_class, gold_by_query_id, statistics
                    ),
                )
                findings.append(
                    ControlFinding(run_configuration.arm_cell_id, control.preparation_finding)
                )
                case_count += len(answered)
        self._dependencies.sink.commit()
        return ControlRunOutcome(
            scored_cell_count=len(findings), case_count=case_count, findings=tuple(findings)
        )

    def _answer(
        self,
        control: Detector,
        corpus_slice: CorpusSlice,
        reporting_queries: Sequence[EvaluationQuery],
        cases: Sequence[EvaluationQuery],
        rung_event_ids: tuple[str, ...],
    ) -> tuple[list[AnsweredCase], IndexStatistics]:
        """Every case, put to a control prepared on the whole rung: what each case was shown."""
        clock = self._dependencies.controls.clock
        started_seconds = clock.monotonic_seconds()
        control.prepare(corpus_slice, reporting_queries)
        statistics = IndexStatistics(
            document_count=len(rung_event_ids),
            build_seconds=clock.monotonic_seconds() - started_seconds,
            size_bytes=0,
        )
        answered = [
            AnsweredCase(
                expected=query.expected,
                evidence_event_ids=rung_event_ids,
                generation=control.decide(query),
            )
            for query in cases
        ]
        return answered, statistics

    def _record(
        self,
        run_configuration: RunConfiguration,
        answered: Sequence[AnsweredCase],
        request: ScoringRequest,
    ) -> None:
        """The verdict row and each case's row, as `run verdicts` writes them. A control reads no
        tokens, so no price could make it cost anything."""
        sink = self._dependencies.sink
        sink.record_verdict(
            run_configuration,
            self._dependencies.scorer.score(answered, request, TokenPrices.free()),
        )
        sink.record_case_outcomes(run_configuration, score_each_case(answered, request))

    def _options_of_every_control(
        self, plan: SweepPlan
    ) -> Mapping[str, Mapping[str, ProtocolValue]]:
        """Each planned control's one configuration, refused before anything reads the rung.

        A control has no ranked list, so nothing can select among several configurations of it,
        and an arm that is not a control belongs to `run verdicts`, where its evidence goes to a
        generator.
        """
        not_controls = [arm.arm_id for arm in plan.arms if not is_registered_control(arm.arm_id)]
        if not_controls:
            raise UnknownArmError(
                f"run controls answers with controls only, and {not_controls} are not; the "
                f"controls registered are {list(registered_control_ids())}. An arm's verdicts come "
                "from run verdicts"
            )
        for arm in plan.arms:
            if arm.swept_configuration_count != 1:
                raise SelectionSplitViolationError(
                    f"{arm.arm_id} has no ranked list, so nothing can select among the "
                    f"{arm.swept_configuration_count} configurations its plan offers; plan one"
                )
        return {arm.arm_id: arm.options_to_try[0] for arm in plan.arms}

    def _corpus_slice(self, plan: SweepPlan, rung_size: int) -> CorpusSlice:
        try:
            return self._dependencies.slice_by_rung_size[rung_size]
        except KeyError as absent:
            raise InvalidConfigurationError(
                f"{plan.corpus_id} has no slice built at rung {rung_size}"
            ) from absent
