"""The sweep runner: arm x rung x class, selected on one split and reported on the other.

The two rules this file exists to hold are the ones no number in the results table can reveal
once they have been broken: a configuration chosen on the queries it is then reported on, and an
arm that swept thousands of configurations compared against one that swept twelve as though they
had the same number of chances. A third joins them for a sweep resumed from a trail: a score
reused from one is a score of exactly what would have been measured, or it is not reused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from types import MappingProxyType

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.in_memory_result_sink import InMemoryResultSink
from bakeoff.adapters.in_memory_sweep_progress import InMemorySweepProgress
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.retrieval_sweep import RetrievalSweep, SweepDependencies
from bakeoff.domain.errors import (
    EmptyGoldSetError,
    InvalidConfigurationError,
    SelectionSplitViolationError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.domain.retrieval_scoring import RankedListScorer
from bakeoff.domain.sweep_plan import ArmSweep, ClosedSelection, RecordedMeasurement, SweepPlan
from bakeoff.entrypoints.compose import Composition
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import equals_predicate, make_query

CORPUS_ID = "fixture"
RUNG_SIZE = 12
ARM_ID = "rotating"

# alice appears on e3 alone, so a point lookup for her has exactly one gold event.
EVENTS = (
    make_event("e1", "09:00:00", user="bob"),
    make_event("e2", "09:01:00", user="carol"),
    make_event("e3", "09:02:00", user="alice"),
    make_event("e4", "09:03:00", user="dave"),
)


class RotatingArm:
    """Returns the slice in a fixed order, rotated by however many places its options ask for.

    Not a retriever: a dial the sweep can turn, so a test can say which configuration ought to
    win and check that the runner picked it.
    """

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        self._store = dependencies.event_store
        offset = options.get("offset", 0)
        self._offset = offset if isinstance(offset, int) else 0
        self._fails_while_indexing = options.get("fails_while_indexing") is True
        self._events: tuple[NormalizedEvent, ...] = ()
        self.queries_seen: list[str] = []

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        if self._fails_while_indexing:
            raise RuntimeError("the arm fell over while indexing")
        self._events = tuple(self._store.read(corpus_slice))
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=1)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        self.queries_seen.append(query.query_id)
        rotated = self._events[self._offset :] + self._events[: self._offset]
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=event.event_id,
                    rendered_text=event.message,
                    score=1.0 / rank,
                    rank=rank,
                )
                for rank, event in enumerate(rotated[:depth], start=1)
            ),
            retrieval_latency_ms=1.0,
            config_hash="test",
        )


class ArmsTheSweepBuilt:
    """Every arm the sweep constructed, in the order it constructed them."""

    def __init__(self) -> None:
        self.in_order: list[RotatingArm] = []

    @property
    def queries_asked_for(self) -> set[str]:
        return {query_id for arm in self.in_order for query_id in arm.queries_seen}

    @property
    def last(self) -> RotatingArm:
        return self.in_order[-1]


@pytest.fixture
def arms_built(empty_arm_registry: None) -> ArmsTheSweepBuilt:  # noqa: ARG001 - clears the registry
    built = ArmsTheSweepBuilt()

    @register_arm(ARM_ID)
    def build(dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> RotatingArm:
        arm = RotatingArm(dependencies, options)
        built.in_order.append(arm)
        return arm

    return built


# q2 is authored for a larger rung than this plan sweeps: its bedrock was never pinned here.
MINIMUM_RUNG_BY_QUERY_ID = {"q2": RUNG_SIZE * 10}


def queries_of() -> tuple[EvaluationQuery, ...]:
    return tuple(
        make_query(
            f"q{index}",
            corpus_id=CORPUS_ID,
            minimum_rung=MINIMUM_RUNG_BY_QUERY_ID.get(f"q{index}", RUNG_SIZE),
        )
        for index in range(1, 5)
    )


def split_of(*tuning_query_ids: str) -> QuerySplit:
    return QuerySplit(
        seed=1,
        tuning_share=0.5,
        roles={
            query.query_id: (
                SplitRole.TUNING if query.query_id in tuning_query_ids else SplitRole.REPORTING
            )
            for query in queries_of()
        },
    )


def dependencies_of(
    composition: Composition,
    split: QuerySplit,
    sink: InMemoryResultSink,
    progress: InMemorySweepProgress | None = None,
) -> SweepDependencies:
    corpus_slice = CorpusSlice(
        corpus_id=CORPUS_ID,
        rung_size=RUNG_SIZE,
        subsample_seed=1,
        manifest_hash="abc",
        event_count=len(EVENTS),
    )
    store = InMemoryEventStore()
    store.write(corpus_slice, EVENTS)
    protocol: ProtocolConstants = composition.protocol
    return SweepDependencies(
        arms=ArmDependencies(
            protocol=protocol,
            event_store=store,
            clock=SystemClock(),
            new_lexical_index=lambda _options: (_ for _ in ()).throw(
                InvalidConfigurationError("this arm builds no lexical index")
            ),
            new_vector_index=lambda _options: NumpyVectorIndex(),
            new_embedding_model=FakeEmbeddingModel,
            new_reranker=FakeReranker,
            new_token_counter=FakeTokenCounter,
        ),
        scorer=RankedListScorer(),
        sink=sink,
        progress=InMemorySweepProgress() if progress is None else progress,
        split=split,
        queries=queries_of(),
        slice_by_rung_size={RUNG_SIZE: corpus_slice},
        reference_run=composition.reference_run,
    )


def plan_of(*offsets: int) -> SweepPlan:
    return plan_trying(*({"offset": offset} for offset in offsets))


def plan_trying(*options: Mapping[str, ProtocolValue]) -> SweepPlan:
    return SweepPlan(
        corpus_id=CORPUS_ID,
        rung_sizes=(RUNG_SIZE,),
        query_classes=(QueryClass.POINT_LOOKUP,),
        arms=(ArmSweep(arm_id=ARM_ID, options_to_try=options),),
    )


def test_selection_is_measured_on_the_tuning_split_and_never_the_other(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))

    sweep.select(plan_of(0, 2))

    assert arms_built.queries_asked_for == {"q1"}


@pytest.mark.usefixtures("arms_built")
def test_the_configuration_that_scored_best_on_tuning_is_the_one_chosen(
    composition: Composition,
) -> None:
    # Gold for every query is e3. Offset 2 puts e3 at rank 1 (mrr 1.0); offset 0 leaves it at
    # rank 3 (mrr 1/3). The runner must choose on mrr, the protocol's POINT_LOOKUP metric.
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))

    selection = sweep.select(plan_of(0, 2))

    chosen = selection.for_cell(ARM_ID, RUNG_SIZE, QueryClass.POINT_LOOKUP)
    assert chosen.options == {"offset": 2}
    assert chosen.selection_metric == "mrr"
    assert chosen.selection_score == pytest.approx(1.0)
    assert chosen.swept_configuration_count == 2


def test_reporting_touches_the_reporting_split_and_writes_one_row_for_the_cell(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    sink = InMemoryResultSink()
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), sink))
    plan = plan_of(0, 2)

    sweep.report(plan, sweep.select(plan))

    assert set(arms_built.last.queries_seen) == {"q3", "q4"}
    rows = sink.rows_of(f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}")
    assert len(rows) == 1
    assert rows[0]["arm_id"] == ARM_ID
    assert rows[0]["mrr"] == pytest.approx(1.0)


@pytest.mark.usefixtures("arms_built")
def test_reporting_writes_what_each_reporting_query_scored_beside_the_mean(
    composition: Composition,
) -> None:
    """The paired tests read these; tuning queries never reach them, as they never reach a mean."""
    sink = InMemoryResultSink()
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), sink))
    plan = plan_of(0, 2)

    sweep.report(plan, sweep.select(plan))

    outcome_rows = sink.query_outcome_rows_of(f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}")
    assert {row["query_id"] for row in outcome_rows} == {"q3", "q4"}
    assert {row["arm_id"] for row in outcome_rows} == {ARM_ID}
    mean_row = sink.rows_of(f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}")[0]
    reciprocal_ranks = [float(row["mrr"]) for row in outcome_rows]
    assert sum(reciprocal_ranks) / len(reciprocal_ranks) == pytest.approx(float(mean_row["mrr"]))


@pytest.mark.usefixtures("arms_built")
def test_an_arm_the_selection_never_closed_is_refused_at_reporting_time(
    composition: Composition,
) -> None:
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))

    with pytest.raises(SelectionSplitViolationError, match=ARM_ID):
        sweep.report(plan_of(0, 2), ClosedSelection(corpus_id=CORPUS_ID, chosen=()))


@pytest.mark.usefixtures("arms_built")
def test_a_selection_naming_a_configuration_the_plan_never_offered_is_refused(
    composition: Composition,
) -> None:
    """A closed selection can be read back from a file to report again; editing that file would
    be choosing on the reporting split, so nothing outside the plan is ever measured on it."""
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))
    chosen = sweep.select(plan_of(0, 2)).chosen[0]
    edited = ClosedSelection(
        corpus_id=CORPUS_ID, chosen=(replace(chosen, options=MappingProxyType({"offset": 1})),)
    )

    with pytest.raises(SelectionSplitViolationError, match="never offered"):
        sweep.report(plan_of(0, 2), edited)


@pytest.mark.usefixtures("arms_built")
def test_a_selection_naming_two_configurations_for_one_cell_is_refused(
    composition: Composition,
) -> None:
    # Protocol `sweep.reported_configurations_per_arm_per_cell`: one per arm per cell is what
    # keeps the Holm-Bonferroni correction honest about how many chances an arm had.
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))
    selection = sweep.select(plan_of(0, 2))

    with pytest.raises(InvalidConfigurationError, match="twice"):
        ClosedSelection(corpus_id=CORPUS_ID, chosen=selection.chosen + selection.chosen)


@pytest.mark.usefixtures("arms_built")
def test_gold_is_computed_once_per_cell_however_many_configurations_are_swept(
    composition: Composition,
) -> None:
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))

    sweep.select(plan_of(0, 1, 2, 3))

    assert sweep.gold_build_count == 1


def test_a_query_authored_for_a_larger_rung_is_not_measured_at_a_smaller_one(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    # q2's bedrock was pinned at a rung ten times this one, so its gold here would come back
    # empty. The scorer reads an empty gold set as a null query and drops it from every
    # recall-shaped metric, which would quietly shrink the cell and pollute null_score_margin
    # with a query that is not a designed null query at all.
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink()))

    sweep.select(plan_of(0, 2))

    assert "q2" not in arms_built.queries_asked_for


@pytest.mark.usefixtures("arms_built")
def test_a_cell_whose_every_query_is_authored_above_its_rung_says_so(
    composition: Composition,
) -> None:
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q2"), InMemoryResultSink()))

    with pytest.raises(InvalidConfigurationError, match="minimum rung"):
        sweep.select(plan_of(0))


def queries_with_no_gold_on_the_reporting_side() -> tuple[EvaluationQuery, ...]:
    """q1 looks for alice, who is on e3. q3 and q4 look for mallory, who is on no event of the
    rung, so their gold here is empty and the scorer would read both as null queries."""
    nobody = equals_predicate("user_name", "mallory")
    return (
        make_query("q1", corpus_id=CORPUS_ID, minimum_rung=RUNG_SIZE),
        make_query("q3", corpus_id=CORPUS_ID, minimum_rung=RUNG_SIZE, predicate=nobody),
        make_query("q4", corpus_id=CORPUS_ID, minimum_rung=RUNG_SIZE, predicate=nobody),
    )


def test_a_cell_with_no_answerable_query_on_the_split_read_is_refused_before_measuring(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    # Every recall-shaped mean of such a cell is a mean of nothing: the table would carry a row
    # of zeros beside an empty per-query table that no paired test can read, and DuckDB refuses
    # to write the empty table only at commit, after every other cell has been measured.
    sink = InMemoryResultSink()
    split = QuerySplit(
        seed=1,
        tuning_share=0.5,
        roles={"q1": SplitRole.TUNING, "q3": SplitRole.REPORTING, "q4": SplitRole.REPORTING},
    )
    sweep = RetrievalSweep(
        replace(
            dependencies_of(composition, split, sink),
            queries=queries_with_no_gold_on_the_reporting_side(),
        )
    )
    plan = plan_of(0, 2)
    selection = sweep.select(plan)

    with pytest.raises(EmptyGoldSetError, match=r"fixture/POINT_LOOKUP/12.*\['q3', 'q4'\]"):
        sweep.report(plan, selection)

    assert not {"q3", "q4"} & arms_built.queries_asked_for
    assert sink.table_names == ()


@pytest.mark.usefixtures("arms_built")
def test_a_tuning_side_with_no_answerable_query_is_refused_too(composition: Composition) -> None:
    """Selecting on nothing but null queries would choose on a score of zero for everyone."""
    split = QuerySplit(
        seed=1,
        tuning_share=0.5,
        roles={"q1": SplitRole.REPORTING, "q3": SplitRole.TUNING, "q4": SplitRole.TUNING},
    )
    sweep = RetrievalSweep(
        replace(
            dependencies_of(composition, split, InMemoryResultSink()),
            queries=queries_with_no_gold_on_the_reporting_side(),
        )
    )

    with pytest.raises(EmptyGoldSetError, match="tuning"):
        sweep.select(plan_of(0))


def test_a_cell_that_cannot_be_measured_is_refused_before_any_other_cell_is_measured(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    # The plan's first cell (a point lookup for alice, on e3) can be measured; its second (a chain
    # whose seed run labels no event of this rung) cannot. Every cell is built before any is
    # measured, so a sweep hours long does not reach its last cell to find it has nothing to read.
    split = QuerySplit(
        seed=1, tuning_share=1.0, roles={"q1": SplitRole.TUNING, "c1": SplitRole.TUNING}
    )
    queries = (
        make_query("q1", corpus_id=CORPUS_ID, minimum_rung=RUNG_SIZE),
        make_query("c1", QueryClass.CHAIN, corpus_id=CORPUS_ID, minimum_rung=RUNG_SIZE),
    )
    sweep = RetrievalSweep(
        replace(dependencies_of(composition, split, InMemoryResultSink()), queries=queries)
    )
    plan = SweepPlan(
        corpus_id=CORPUS_ID,
        rung_sizes=(RUNG_SIZE,),
        query_classes=(QueryClass.POINT_LOOKUP, QueryClass.CHAIN),
        arms=(ArmSweep(arm_id=ARM_ID, options_to_try=({"offset": 0},)),),
    )

    with pytest.raises(EmptyGoldSetError, match="CHAIN"):
        sweep.select(plan)

    assert arms_built.in_order == []


@pytest.mark.usefixtures("arms_built")
def test_every_configuration_tried_reaches_the_progress_trail_in_the_order_it_was_measured(
    composition: Composition,
) -> None:
    progress = InMemorySweepProgress()
    sweep = RetrievalSweep(
        dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink(), progress)
    )

    sweep.select(plan_of(0, 2))

    assert [measured.run_configuration.arm_options for measured in progress.measured] == [
        {"offset": 0},
        {"offset": 2},
    ]
    assert [
        (measured.measured_count, measured.planned_count) for measured in progress.measured
    ] == [
        (1, 2),
        (2, 2),
    ]
    assert {measured.split_role for measured in progress.measured} == {SplitRole.TUNING}
    assert progress.measured[1].selection_metric == "mrr"
    assert all(measured.measurement_seconds >= 0 for measured in progress.measured)


@pytest.mark.usefixtures("arms_built")
def test_reporting_adds_one_measurement_per_arm_per_cell_on_the_reporting_split(
    composition: Composition,
) -> None:
    progress = InMemorySweepProgress()
    sweep = RetrievalSweep(
        dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink(), progress)
    )
    plan = plan_of(0, 2)

    sweep.report(plan, sweep.select(plan))

    reported = [
        measured for measured in progress.measured if measured.split_role is SplitRole.REPORTING
    ]
    assert [(measured.measured_count, measured.planned_count) for measured in reported] == [(1, 1)]
    assert reported[0].run_configuration.arm_options == {"offset": 2}


@pytest.mark.usefixtures("arms_built")
def test_a_sweep_that_dies_midway_has_already_handed_over_everything_it_measured(
    composition: Composition,
) -> None:
    # The results table stays all-or-nothing; the trail is what survives the crash.
    progress = InMemorySweepProgress()
    sink = InMemoryResultSink()
    sweep = RetrievalSweep(dependencies_of(composition, split_of("q1", "q2"), sink, progress))
    plan = plan_trying({"offset": 2}, {"offset": 0, "fails_while_indexing": True})

    with pytest.raises(RuntimeError, match="indexing"):
        sweep.select(plan)

    assert [measured.run_configuration.arm_options for measured in progress.measured] == [
        {"offset": 2}
    ]
    assert progress.measured[0].planned_count == 2
    assert sink.table_names == ()


@pytest.mark.usefixtures("arms_built")
def test_a_query_the_split_never_assigned_is_refused_before_anything_is_measured(
    composition: Composition,
) -> None:
    dependencies = dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink())
    unassigned = make_query("q9", corpus_id=CORPUS_ID, minimum_rung=RUNG_SIZE)
    sweep = RetrievalSweep(replace(dependencies, queries=(*dependencies.queries, unassigned)))

    with pytest.raises(InvalidConfigurationError, match="q9"):
        sweep.select(plan_of(0))


def trail_of_an_uninterrupted_sweep(
    composition: Composition, plan: SweepPlan, *, is_reported: bool = False
) -> InMemorySweepProgress:
    """What a sweep that ran to the end put on its trail, which the tests below cut or alter."""
    trail = InMemorySweepProgress()
    sweep = RetrievalSweep(
        dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink(), trail)
    )
    selection = sweep.select(plan)
    if is_reported:
        sweep.report(plan, selection)
    return trail


def recorded_on(trail: InMemorySweepProgress) -> tuple[RecordedMeasurement, ...]:
    """What `read_sweep_trail` hands back from a file holding these measurements."""
    return tuple(measured.recorded for measured in trail.measured)


def resumed_from(
    composition: Composition,
    earlier: tuple[RecordedMeasurement, ...],
    trail: InMemorySweepProgress | None = None,
    sink: InMemoryResultSink | None = None,
) -> RetrievalSweep:
    dependencies = dependencies_of(
        composition, split_of("q1", "q2"), InMemoryResultSink() if sink is None else sink, trail
    )
    return RetrievalSweep(replace(dependencies, earlier_measurements=earlier))


def test_a_sweep_resumed_from_half_its_trail_measures_the_rest_and_closes_the_same(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    plan = plan_of(0, 1, 2, 3)
    first_trail = InMemorySweepProgress()
    uninterrupted = RetrievalSweep(
        dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink(), first_trail)
    ).select(plan)
    built_before = len(arms_built.in_order)
    second_trail = InMemorySweepProgress()

    sweep = resumed_from(composition, recorded_on(first_trail)[:2], second_trail)

    assert sweep.select(plan) == uninterrupted
    assert len(arms_built.in_order) - built_before == 2
    assert (sweep.reused_configuration_count, sweep.measured_configuration_count) == (2, 2)
    # The new trail holds the whole selection, so it can be resumed from in its turn.
    assert [measured.is_reused for measured in second_trail.measured] == [True, True, False, False]
    assert [measured.measured_count for measured in second_trail.measured] == [1, 2, 3, 4]
    assert [(earlier.reuse_key, earlier.metrics) for earlier in recorded_on(second_trail)] == [
        (earlier.reuse_key, earlier.metrics) for earlier in recorded_on(first_trail)
    ]


@pytest.mark.usefixtures("arms_built")
def test_a_reused_measurement_keeps_the_costs_its_trail_recorded(composition: Composition) -> None:
    """Index build time, index size and latency are what measuring the configuration took. The
    nothing that reusing it took would read as an arm that costs nothing to build."""
    plan = plan_of(0, 2)
    earlier = recorded_on(trail_of_an_uninterrupted_sweep(composition, plan))[0]
    costly = replace(
        earlier,
        metrics=replace(
            earlier.metrics,
            index_build_seconds=24.5,
            index_size_bytes=40_800_256,
            p50_latency_ms=32.0,
            p95_latency_ms=125.0,
        ),
        measurement_seconds=34.5,
    )
    second_trail = InMemorySweepProgress()

    resumed_from(composition, (costly,), second_trail).select(plan)

    reused = second_trail.measured[0]
    assert reused.is_reused
    assert reused.metrics == costly.metrics
    assert reused.measurement_seconds == 34.5


ELSEWHERE: Mapping[str, Callable[[RecordedMeasurement], RecordedMeasurement]] = {
    "another configuration": lambda earlier: replace(earlier, config_hash="f" * 64),
    "another cell": lambda earlier: replace(
        earlier, arm_cell_id=f"{CORPUS_ID}/CHAIN/{RUNG_SIZE}/{ARM_ID}"
    ),
    "the other side of the split": lambda earlier: replace(earlier, split_role=SplitRole.REPORTING),
    "other queries or another build": lambda earlier: replace(earlier, cell_digest="0" * 64),
}


@pytest.mark.parametrize("moved", ELSEWHERE.values(), ids=list(ELSEWHERE))
def test_a_measurement_that_differs_in_anything_that_determined_it_is_measured_again(
    composition: Composition,
    arms_built: ArmsTheSweepBuilt,
    moved: Callable[[RecordedMeasurement], RecordedMeasurement],
) -> None:
    plan = plan_of(0, 2)
    earlier = tuple(
        moved(measurement)
        for measurement in recorded_on(trail_of_an_uninterrupted_sweep(composition, plan))
    )
    built_before = len(arms_built.in_order)

    sweep = resumed_from(composition, earlier)
    sweep.select(plan)

    assert len(arms_built.in_order) - built_before == 2
    assert sweep.reused_configuration_count == 0


@pytest.mark.usefixtures("arms_built")
def test_a_query_reauthored_under_the_identifier_it_had_is_measured_again(
    composition: Composition,
) -> None:
    """Gold is cached on identifiers alone, which holds inside one process. Across two, a query
    that asks something else is another measurement, and the cell digest holds each one in full."""
    plan = plan_of(0, 2)
    earlier = recorded_on(trail_of_an_uninterrupted_sweep(composition, plan))
    dependencies = dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink())
    reauthored = tuple(
        replace(query, text="Where does alice show up?") if query.query_id == "q1" else query
        for query in dependencies.queries
    )
    sweep = RetrievalSweep(replace(dependencies, queries=reauthored, earlier_measurements=earlier))

    sweep.select(plan)

    assert sweep.reused_configuration_count == 0


@pytest.mark.usefixtures("arms_built")
def test_a_rung_built_again_under_another_manifest_is_measured_again(
    composition: Composition,
) -> None:
    """Mode R leaves `rung_manifest_hash` unresolved, so a rung mined with Drain3 and one mined
    without give a configuration one config hash. Only the cell digest tells the two apart."""
    plan = plan_of(0, 2)
    earlier = recorded_on(trail_of_an_uninterrupted_sweep(composition, plan))
    second_trail = InMemorySweepProgress()
    dependencies = dependencies_of(
        composition, split_of("q1", "q2"), InMemoryResultSink(), second_trail
    )
    rebuilt = replace(dependencies.slice_by_rung_size[RUNG_SIZE], manifest_hash="def")
    sweep = RetrievalSweep(
        replace(dependencies, slice_by_rung_size={RUNG_SIZE: rebuilt}, earlier_measurements=earlier)
    )

    sweep.select(plan)

    assert sweep.reused_configuration_count == 0
    assert [measured.run_configuration.config_hash for measured in second_trail.measured] == [
        measurement.config_hash for measurement in earlier
    ]


def test_reporting_is_measured_again_from_a_trail_that_holds_it(
    composition: Composition, arms_built: ArmsTheSweepBuilt
) -> None:
    """A trail keeps each configuration's means but not what each query scored, and the per-query
    table the paired tests read needs both."""
    plan = plan_of(0, 2)
    earlier = recorded_on(trail_of_an_uninterrupted_sweep(composition, plan, is_reported=True))
    built_before = len(arms_built.in_order)
    sink = InMemoryResultSink()

    sweep = resumed_from(composition, earlier, sink=sink)
    sweep.report(plan, sweep.select(plan))

    assert {measurement.split_role for measurement in earlier} == set(SplitRole)
    assert (sweep.reused_configuration_count, sweep.measured_configuration_count) == (2, 1)
    assert len(arms_built.in_order) - built_before == 1
    outcome_rows = sink.query_outcome_rows_of(f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}")
    assert {row["query_id"] for row in outcome_rows} == {"q3", "q4"}


def protocol_bumped(protocol: ProtocolConstants) -> ProtocolConstants:
    return replace(protocol, version="2.0.0")


def protocol_with_one_value_changed(protocol: ProtocolConstants) -> ProtocolConstants:
    """A value no run configuration carries, under the same version: exactly the edit a version
    check alone would let through."""
    path = "ground_truth.null_case_share_target"
    entry = protocol.entries[path]
    return replace(protocol, entries=dict(protocol.entries) | {path: replace(entry, value=0.2)})


@pytest.mark.usefixtures("arms_built")
@pytest.mark.parametrize("changed", [protocol_bumped, protocol_with_one_value_changed])
def test_a_trail_taken_under_another_protocol_is_measured_again(
    composition: Composition, changed: Callable[[ProtocolConstants], ProtocolConstants]
) -> None:
    """The config hash carries only some protocol values; tokenising, chunking and metric depths
    change a score as well, so the cell digest carries the whole protocol."""
    plan = plan_of(0, 1, 2, 3)
    earlier = recorded_on(trail_of_an_uninterrupted_sweep(composition, plan))
    dependencies = dependencies_of(composition, split_of("q1", "q2"), InMemoryResultSink())
    sweep = RetrievalSweep(
        replace(
            dependencies,
            arms=replace(dependencies.arms, protocol=changed(composition.protocol)),
            earlier_measurements=earlier,
        )
    )

    sweep.select(plan)

    assert (sweep.reused_configuration_count, sweep.measured_configuration_count) == (0, 4)
