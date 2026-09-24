"""The mode-R sweep: arm x rung x class, selected on one split and reported on the other.

Two steps, not one, because the protocol treats them as two. `select` reads the tuning split and
chooses each arm's single configuration per cell. `report` reads the reporting split, and it
cannot be called without the closed selection that `select` returns, so the sequence is not a
convention anyone has to remember.

Gold is computed once per cell and shared by every arm and every configuration measured in it:
it is a function of the query and the rung, and nothing an arm does can change it.

Every measurement, on either split, reaches the progress trail the moment it is scored. The
results table still commits whole or not at all; the trail is what a sweep that dies keeps.

**A sweep handed that trail (`earlier_measurements`) measures only what it does not hold.** A
tuning measurement is reused where its config hash, the arm's slot in its cell, the side of the
split and the cell digest are all unchanged, and measured again otherwise. The cell digest is what
the config hash leaves out: the build of the rung, which mode R leaves unresolved in
`rung_manifest_hash` (a rung mined with Drain3 and one mined without share a hash), and every query
on that side of the split, in full and in order. Selection reads nothing of a measurement but its
metrics, so a resumed sweep closes on the winners an uninterrupted one would have, with the same
scores. A reused measurement goes on the new trail too, with the costs it recorded, so the new
trail can be resumed from in its turn.

Reporting reuses nothing. A trail keeps each configuration's means but not what each query scored,
and the per-query tables the paired tests read need both, so reporting is measured again. It is one
configuration per arm per cell, cheap beside the selection it follows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from bakeoff.application.arm_registry import ArmDependencies, build_arm
from bakeoff.application.ports import ResultSink, RetrievalScorer, Retriever, SweepProgress
from bakeoff.domain.errors import (
    EmptyGoldSetError,
    InvalidConfigurationError,
    SelectionSplitViolationError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.gold import GoldSet, compute_gold
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.metrics import QueryOutcome, RetrievalMetrics, ScoringRequest
from bakeoff.domain.pipeline_stages import Stage, StageCache, StagedPipeline
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass, digest_of_queries
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.result_rows import retrieval_result_row
from bakeoff.domain.retrieval import RetrievalResult
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.sweep_plan import (
    ClosedSelection,
    MeasuredConfiguration,
    RecordedMeasurement,
    SelectedConfiguration,
    SweepPlan,
)

SELECTION_METRIC_PATH = "sweep.selection_metric"


@dataclass(frozen=True, slots=True)
class SweepDependencies:
    """What the composition root hands the sweep, as against what a plan chooses."""

    arms: ArmDependencies
    scorer: RetrievalScorer
    sink: ResultSink
    progress: SweepProgress
    split: QuerySplit
    queries: tuple[EvaluationQuery, ...]
    slice_by_rung_size: Mapping[int, CorpusSlice]
    reference_run: RunConfiguration
    """Every field the protocol holds constant across arms, resolved once. The sweep replaces the
    four coordinates of a cell and its arm's options, and touches nothing else."""
    earlier_measurements: tuple[RecordedMeasurement, ...] = ()
    """What an earlier sweep's trail holds, reused by selection wherever nothing has changed."""


@dataclass(frozen=True, slots=True)
class _Cell:
    """One rung and class, with the queries of one split side and the gold that goes with them."""

    rung_size: int
    query_class: QueryClass
    split_role: SplitRole
    queries: tuple[EvaluationQuery, ...]
    gold_by_query_id: Mapping[str, GoldSet]
    digest: str
    """The slice, the side of the split and its queries: what a config hash does not name."""


@dataclass(slots=True)
class _Tally:
    """How far through one split the sweep is, for the progress trail."""

    planned_count: int
    measured_count: int = 0


@dataclass(frozen=True, slots=True)
class _Measured:
    """One configuration in one cell: its means, and what each query scored on its own."""

    metrics: RetrievalMetrics
    outcomes: tuple[QueryOutcome, ...]


class RetrievalSweep:
    def __init__(self, dependencies: SweepDependencies) -> None:
        self._dependencies = dependencies
        self._events_by_rung: StageCache[tuple[NormalizedEvent, ...]] = StageCache()
        self._gold_by_cell: StageCache[Mapping[str, GoldSet]] = StageCache()
        self._earlier_measurement_by_key = {
            measurement.reuse_key: measurement for measurement in dependencies.earlier_measurements
        }
        self._reused_configuration_count = 0
        self._measured_configuration_count = 0

    @property
    def gold_build_count(self) -> int:
        """How many times gold was actually computed, which a sweep is judged on."""
        return self._gold_by_cell.build_count

    @property
    def reused_configuration_count(self) -> int:
        """How many configurations came back from an earlier sweep's trail, indexed by no arm."""
        return self._reused_configuration_count

    @property
    def measured_configuration_count(self) -> int:
        """How many configurations this sweep indexed and scored itself, on either split."""
        return self._measured_configuration_count

    def select(self, plan: SweepPlan) -> ClosedSelection:
        """Each arm's single configuration per cell, chosen on the tuning split alone."""
        self._require_a_side_for_every_query(plan)
        tally = _Tally(
            planned_count=len(plan.cells) * sum(arm.swept_configuration_count for arm in plan.arms)
        )
        chosen: list[SelectedConfiguration] = []
        for cell in self._every_cell(plan, SplitRole.TUNING):
            for arm in plan.arms:
                chosen.append(
                    self._best_configuration(plan, cell, arm.arm_id, arm.options_to_try, tally)
                )
        return ClosedSelection(corpus_id=plan.corpus_id, chosen=tuple(chosen))

    def report(self, plan: SweepPlan, selection: ClosedSelection) -> None:
        """Measures each arm's chosen configuration on the reporting split and commits the table.

        Refuses any arm whose selection is not closed. Scoring an unselected configuration on the
        reporting split is selection on the reporting split, whatever it is called afterwards.
        """
        self._require_a_side_for_every_query(plan)
        if selection.corpus_id != plan.corpus_id:
            raise InvalidConfigurationError(
                f"selection was closed for {selection.corpus_id}, not {plan.corpus_id}"
            )
        tally = _Tally(planned_count=len(plan.cells) * len(plan.arms))
        for cell in self._every_cell(plan, SplitRole.REPORTING):
            rung_size, query_class = cell.rung_size, cell.query_class
            for arm in plan.arms:
                if not selection.covers(arm.arm_id, rung_size, query_class):
                    raise SelectionSplitViolationError(
                        f"{arm.arm_id} has no closed selection for "
                        f"{rung_size}/{query_class.value}, so the reporting split stays unread"
                    )
                configuration = selection.for_cell(arm.arm_id, rung_size, query_class)
                if not arm.offers(configuration.options):
                    raise SelectionSplitViolationError(
                        f"{arm.arm_id} was selected at {rung_size}/{query_class.value} with "
                        f"{dict(configuration.options)}, which the plan never offered; measuring "
                        "it on the reporting split would be choosing there"
                    )
                run = self._run_configuration(plan, cell, arm.arm_id, configuration.options)
                measured = self._measure(plan, cell, run, tally)
                self._dependencies.sink.record_retrieval(run, measured.metrics)
                self._dependencies.sink.record_query_outcomes(run, measured.outcomes)
        self._dependencies.sink.commit()

    def _best_configuration(
        self,
        plan: SweepPlan,
        cell: _Cell,
        arm_id: str,
        options_to_try: Sequence[Mapping[str, ProtocolValue]],
        tally: _Tally,
    ) -> SelectedConfiguration:
        metric_name = self._selection_metric(cell.query_class)
        scored = [
            (
                self._selection_score(plan, cell, arm_id, options, metric_name, tally),
                position,
                options,
            )
            for position, options in enumerate(options_to_try)
        ]
        # Ties break towards the configuration the arm listed first, so a sweep that gains a
        # configuration at the end cannot change a selection it did not beat.
        best_score, _, best_options = max(scored, key=lambda scored: (scored[0], -scored[1]))
        return SelectedConfiguration(
            arm_id=arm_id,
            rung_size=cell.rung_size,
            query_class=cell.query_class,
            options=best_options,
            selection_metric=metric_name,
            selection_score=best_score,
            swept_configuration_count=len(options_to_try),
        )

    def _selection_score(
        self,
        plan: SweepPlan,
        cell: _Cell,
        arm_id: str,
        options: Mapping[str, ProtocolValue],
        metric_name: str,
        tally: _Tally,
    ) -> float:
        run = self._run_configuration(plan, cell, arm_id, options)
        row = retrieval_result_row(run, self._reused_or_measured(plan, cell, run, tally))
        try:
            score = row[metric_name]
        except KeyError as absent:
            raise InvalidConfigurationError(
                f"{SELECTION_METRIC_PATH} names {metric_name} for "
                f"{cell.query_class.value}, which its results table has no column for"
            ) from absent
        return float(score)

    def _reused_or_measured(
        self, plan: SweepPlan, cell: _Cell, run: RunConfiguration, tally: _Tally
    ) -> RetrievalMetrics:
        """The configuration's metrics from an earlier sweep's trail when it holds exactly this
        configuration measured on exactly this cell, and measured here otherwise; on this sweep's
        trail before it returns, either way."""
        earlier = self._earlier_measurement_by_key.get(
            (run.config_hash, run.arm_cell_id, cell.split_role, cell.digest)
        )
        if earlier is None:
            return self._measure(plan, cell, run, tally).metrics
        self._reused_configuration_count += 1
        self._record(cell, run, earlier.metrics, earlier.measurement_seconds, tally, is_reused=True)
        return earlier.metrics

    def _measure(
        self, plan: SweepPlan, cell: _Cell, run: RunConfiguration, tally: _Tally
    ) -> _Measured:
        clock = self._dependencies.arms.clock
        started_seconds = clock.monotonic_seconds()
        arm = build_arm(run.arm_id, self._dependencies.arms, run.arm_options)
        statistics = arm.index(self._corpus_slice(plan, cell.rung_size))
        request = ScoringRequest.from_protocol(
            self._dependencies.arms.protocol, cell.query_class, cell.gold_by_query_id, statistics
        )
        results = self._retrieve_every_query(arm, cell, request.deepest_metric_depth)
        metrics = self._dependencies.scorer.score(results, request)
        self._measured_configuration_count += 1
        measurement_seconds = clock.monotonic_seconds() - started_seconds
        self._record(cell, run, metrics, measurement_seconds, tally, is_reused=False)
        return _Measured(
            metrics=metrics, outcomes=self._dependencies.scorer.score_each_query(results, request)
        )

    def _record(
        self,
        cell: _Cell,
        run: RunConfiguration,
        metrics: RetrievalMetrics,
        measurement_seconds: float,
        tally: _Tally,
        *,
        is_reused: bool,
    ) -> None:
        tally.measured_count += 1
        self._dependencies.progress.record_measured(
            MeasuredConfiguration(
                split_role=cell.split_role,
                run_configuration=run,
                cell_digest=cell.digest,
                metrics=metrics,
                selection_metric=self._selection_metric(cell.query_class),
                measurement_seconds=measurement_seconds,
                is_reused=is_reused,
                measured_count=tally.measured_count,
                planned_count=tally.planned_count,
            )
        )

    def _retrieve_every_query(
        self, arm: Retriever, cell: _Cell, depth: int
    ) -> tuple[RetrievalResult, ...]:
        return tuple(arm.retrieve(query, depth) for query in cell.queries)

    def _require_a_side_for_every_query(self, plan: SweepPlan) -> None:
        """Every query of this corpus sits on one side of the split, checked before measuring.

        A query the split file never assigned would otherwise surface halfway through a sweep,
        after some cells had already been measured and cached.
        """
        unassigned = sorted(
            query.query_id
            for query in self._dependencies.queries
            if query.corpus_id == plan.corpus_id
            and query.query_id not in self._dependencies.split.roles
        )
        if unassigned:
            raise InvalidConfigurationError(
                f"{plan.corpus_id}: the split assigns no side to {unassigned}"
            )

    def _every_cell(self, plan: SweepPlan, role: SplitRole) -> tuple[_Cell, ...]:
        """Every cell of the plan on one side of the split, each built and checked before any arm
        is measured, so a cell that cannot be measured is refused at the start of a sweep rather
        than hours into it. Gold is cached per cell, so building it first costs nothing later."""
        return tuple(
            self._cell(plan, rung_size, query_class, role) for rung_size, query_class in plan.cells
        )

    def _cell(
        self, plan: SweepPlan, rung_size: int, query_class: QueryClass, role: SplitRole
    ) -> _Cell:
        of_this_class = tuple(
            query
            for query in self._dependencies.queries
            if query.corpus_id == plan.corpus_id
            and query.query_class is query_class
            and self._dependencies.split.role_of(query) is role
        )
        # A query is authored from a rung downwards: below its minimum rung its bedrock was never
        # pinned, so `compute_gold` returns nothing and the scorer reads the query as a null one.
        # It would drop out of every recall-shaped metric and land in `null_score_margin`, and
        # the table would show a cell measured on fewer queries than its neighbours with nothing
        # to say so.
        queries = tuple(query for query in of_this_class if query.minimum_rung <= rung_size)
        if not queries:
            authored_above = len(of_this_class)
            raise InvalidConfigurationError(
                f"{plan.corpus_id}/{query_class.value}/{rung_size} has no {role.value} queries"
                + (
                    f"; all {authored_above} are authored from a higher minimum rung"
                    if authored_above
                    else ""
                )
            )
        gold_by_query_id = self._gold_for_cell(plan, rung_size, query_class, queries)
        # A query with empty gold is a null query, which every recall-shaped metric leaves out.
        # A cell of nothing else has no mean to report: its row would read as zeros beside an
        # empty per-query table no paired test can read, and the sink would refuse that table only
        # at commit, after every other cell had been measured. Refused here, before any arm runs.
        if all(gold.is_null_query for gold in gold_by_query_id.values()):
            raise EmptyGoldSetError(
                f"{plan.corpus_id}/{query_class.value}/{rung_size} has no answerable {role.value} "
                f"query: every one has an empty gold set at this rung, "
                f"{sorted(gold_by_query_id)}"
            )
        return _Cell(
            rung_size=rung_size,
            query_class=query_class,
            split_role=role,
            queries=queries,
            gold_by_query_id=gold_by_query_id,
            digest=canonical_digest(
                {
                    "slice": _slice_identity(self._corpus_slice(plan, rung_size)),
                    "protocol": _protocol_identity(self._dependencies.arms.protocol),
                    "query_class": query_class.value,
                    "split_role": role.value,
                    "queries": digest_of_queries(queries),
                }
            ),
        )

    def _gold_for_cell(
        self,
        plan: SweepPlan,
        rung_size: int,
        query_class: QueryClass,
        queries: Sequence[EvaluationQuery],
    ) -> Mapping[str, GoldSet]:
        corpus_slice = self._corpus_slice(plan, rung_size)
        pipeline = StagedPipeline(
            (
                # Every field of the slice, not `slice_id`: that spells corpus, rung and seed
                # and leaves out `manifest_hash`, which is what tells a Drain3 build from a
                # no-op one and one bedrock pinning from another.
                Stage("normalise", {"slice": _slice_identity(corpus_slice)}),
                Stage(
                    "gold",
                    {
                        "class": query_class.value,
                        "queries": tuple(sorted(query.query_id for query in queries)),
                    },
                ),
            )
        )
        return self._gold_by_cell.build_once(
            pipeline.key_through("gold"),
            lambda: {
                query.query_id: compute_gold(query, self._rung_events(pipeline, corpus_slice))
                for query in queries
            },
        )

    def _rung_events(
        self, pipeline: StagedPipeline, corpus_slice: CorpusSlice
    ) -> tuple[NormalizedEvent, ...]:
        return self._events_by_rung.build_once(
            pipeline.key_through("normalise"),
            lambda: tuple(self._dependencies.arms.event_store.read(corpus_slice)),
        )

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
        return replace(
            self._dependencies.reference_run,
            corpus_id=plan.corpus_id,
            rung_size=cell.rung_size,
            query_class=cell.query_class,
            arm_id=arm_id,
            arm_options=options,
        )

    def _selection_metric(self, query_class: QueryClass) -> str:
        by_class = self._dependencies.arms.protocol.require_mapping(SELECTION_METRIC_PATH)
        metric_name = by_class.get(query_class.value)
        if not isinstance(metric_name, str):
            raise InvalidConfigurationError(
                f"{SELECTION_METRIC_PATH} names no metric for {query_class.value}"
            )
        return metric_name


def _protocol_identity(protocol: ProtocolConstants) -> str:
    """Every protocol value and the version, for the cell digest a resumed sweep reuses by.

    The config hash names only the protocol values a run configuration carries, while tokenising,
    chunking, top-k and metric depths change a score as surely. A trail taken under another protocol
    is therefore measured again rather than reused, whether or not its version was bumped."""
    return canonical_digest(
        {
            "version": protocol.version,
            "values": {path: entry.value for path, entry in sorted(protocol.entries.items())},
        }
    )


def _slice_identity(corpus_slice: CorpusSlice) -> Mapping[str, ProtocolValue]:
    """Everything that makes a slice the slice it is, as stage settings."""
    return {
        "corpus_id": corpus_slice.corpus_id,
        "rung_size": corpus_slice.rung_size,
        "subsample_seed": corpus_slice.subsample_seed,
        "manifest_hash": corpus_slice.manifest_hash,
    }
