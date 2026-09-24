"""Mode E for C1 and C2, on a rung small enough to check by hand.

    e1 09:00 u1 accepted       e2 10:00 u2 failed (r1)     e3 11:00 u3 accepted
    e4 12:00 u4 failed (r1)    e5 13:00 u5 accepted, and e6 13:01 u5 a Suricata alert
    e7 15:00 u7 failed (r1)

Six session windows, so C1's chronological 80/20 puts e1 to e4 on the earlier side. On the
reporting side: q1 (u4's attack, anchored in e4), q2 (u5's benign session, anchored in e5) and
q3 (a null lookup anchored in e3). q0 is on the tuning side and is never answered.

C1 judges q1 by e1 and e2 alone, e3 and e4 being reporting windows, and has learned e2's failed
password: malicious. It judges q2 and q3 by the same two windows: benign. C2 fires only in u5's
session, so it misses q1 and cries wolf on q2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.in_memory_generation_trail import InMemoryGenerationTrail
from bakeoff.adapters.in_memory_result_sink import InMemoryResultSink
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.control_registry import (
    ControlDependencies,
    build_control,
    is_registered_control,
)
from bakeoff.application.control_run import (
    ControlRun,
    ControlRunDependencies,
    ControlRunOutcome,
)
from bakeoff.application.verdict_run import VerdictRun, VerdictRunDependencies
from bakeoff.domain.errors import (
    InvalidConfigurationError,
    SelectionSplitViolationError,
    UnknownArmError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.prompts import NO_PROMPT_TEMPLATE_ID, AnswerVocabulary
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.domain.sweep_plan import ArmSweep, ClosedSelection, SweepPlan
from bakeoff.domain.verdict_scoring import CaseScorer
from bakeoff.domain.verdicts import TokenPrices, VerdictClassification
from bakeoff.entrypoints.compose import Composition
from event_builders import make_event
from fake_classifier import MODEL_ID, FakeClassifier
from fake_embedding_model import FakeEmbeddingModel
from fake_generator import FakeGenerator
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import equals_predicate, make_query

CORPUS_ID = "fixture"
RUNG_SIZE = 12
TABLE = f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}"
C1 = "c1_classical"
C2 = "c2_rules_floor"
C2_OPTIONS: Mapping[str, ProtocolValue] = {"alert_source_systems": ("suricata",)}
BENIGN = VerdictClassification.BENIGN


def attack(event_id: str, clock: str, user: str) -> NormalizedEvent:
    return make_event(
        event_id,
        clock,
        host="h",
        user=user,
        message="failed password",
        run_id="r1",
        step_label="T1110",
    )


def benign(event_id: str, clock: str, user: str) -> NormalizedEvent:
    return make_event(event_id, clock, host="h", user=user, message="accepted password")


EVENTS = (
    benign("e1", "09:00:00", "u1"),
    attack("e2", "10:00:00", "u2"),
    benign("e3", "11:00:00", "u3"),
    attack("e4", "12:00:00", "u4"),
    benign("e5", "13:00:00", "u5"),
    make_event("e6", "13:01:00", host="h", user="u5", message="ET SCAN", source_system="suricata"),
    attack("e7", "15:00:00", "u7"),
)
SLICE = CorpusSlice(
    corpus_id=CORPUS_ID,
    rung_size=RUNG_SIZE,
    subsample_seed=1,
    manifest_hash="abc",
    event_count=len(EVENTS),
)


def lookup(
    query_id: str,
    user: str,
    anchor: str,
    *,
    classification: VerdictClassification = VerdictClassification.MALICIOUS,
    should_abstain: bool = False,
) -> EvaluationQuery:
    return make_query(
        query_id,
        predicate=equals_predicate("user_name", user),
        anchor_event_id=anchor,
        classification=classification,
        should_abstain=should_abstain,
    )


QUERIES = (
    lookup("q0", "u2", "e2"),
    lookup("q1", "u4", "e4"),
    lookup("q2", "u5", "e5", classification=BENIGN),
    lookup("q3", "nobody", "e3", classification=BENIGN, should_abstain=True),
)
PLAN = SweepPlan(
    corpus_id=CORPUS_ID,
    rung_sizes=(RUNG_SIZE,),
    query_classes=(QueryClass.POINT_LOOKUP,),
    arms=(ArmSweep(C1, ({},)), ArmSweep(C2, (C2_OPTIONS,))),
)


def split_of(queries: Sequence[EvaluationQuery]) -> QuerySplit:
    return QuerySplit(
        seed=1,
        tuning_share=0.25,
        roles={
            query.query_id: SplitRole.TUNING if query.query_id == "q0" else SplitRole.REPORTING
            for query in queries
        },
    )


def store_holding_the_rung() -> InMemoryEventStore:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return store


def control_run(
    composition: Composition,
    sink: InMemoryResultSink,
    *,
    queries: tuple[EvaluationQuery, ...] = QUERIES,
    cases_per_cell: int | None = None,
) -> ControlRun:
    return ControlRun(
        ControlRunDependencies(
            controls=ControlDependencies(
                protocol=composition.protocol,
                event_store=store_holding_the_rung(),
                clock=SystemClock(),
                new_classifier=FakeClassifier,
            ),
            scorer=CaseScorer(),
            sink=sink,
            split=split_of(queries),
            queries=queries,
            slice_by_rung_size={RUNG_SIZE: SLICE},
            reference_run=composition.reference_run,
            cases_per_cell=cases_per_cell,
        )
    )


def verdict_row_of(sink: InMemoryResultSink, arm_id: str) -> Mapping[str, object]:
    (row,) = (row for row in sink.verdict_rows_of(TABLE) if row["arm_id"] == arm_id)
    return row


def run_both(composition: Composition) -> tuple[InMemoryResultSink, ControlRunOutcome]:
    sink = InMemoryResultSink()
    outcome = control_run(composition, sink).run(PLAN)
    return sink, outcome


def test_each_control_writes_a_verdict_row_naming_itself_where_a_generator_would_stand(
    composition: Composition,
) -> None:
    sink, outcome = run_both(composition)

    assert verdict_row_of(sink, C1)["generator_model_version"] == f"{C1}:{MODEL_ID}"
    assert verdict_row_of(sink, C2)["generator_model_version"] == f"{C2}:suricata"
    assert {row["prompt_template_id"] for row in sink.verdict_rows_of(TABLE)} == {
        NO_PROMPT_TEMPLATE_ID
    }
    assert (outcome.scored_cell_count, outcome.case_count) == (2, 6)


def test_the_false_negative_and_false_positive_columns_are_worked_out_by_hand(
    composition: Composition,
) -> None:
    sink, _ = run_both(composition)

    c1 = verdict_row_of(sink, C1)
    c2 = verdict_row_of(sink, C2)
    assert (c1["false_negative_rate"], c1["false_positive_rate"]) == (0.0, 0.0)
    assert (c2["false_negative_rate"], c2["false_positive_rate"]) == (1.0, 0.5)


def test_what_each_case_scored_is_committed_beside_the_verdict_rows(
    composition: Composition,
) -> None:
    """The per-case table the paired tests read, for the reporting split alone."""
    sink, _ = run_both(composition)

    rows = sink.case_outcome_rows_of(TABLE)
    assert sorted((str(row["arm_id"]), str(row["query_id"])) for row in rows) == [
        (control_id, query_id) for control_id in (C1, C2) for query_id in ("q1", "q2", "q3")
    ]
    by_case = {(row["arm_id"], row["query_id"]): row for row in rows}
    assert by_case[(C2, "q1")]["is_missed_as_benign"] is True
    assert by_case[(C1, "q3")]["is_correct_abstention"] is False


def test_what_preparing_each_control_found_is_reported(composition: Composition) -> None:
    """C1's shortcut check is run and reported rather than assumed (BUILD-PLAN phase 5)."""
    _, outcome = run_both(composition)

    finding_by_cell = {finding.arm_cell_id: finding.finding for finding in outcome.findings}
    c1_finding = finding_by_cell[f"{CORPUS_ID}/POINT_LOOKUP/{RUNG_SIZE}/{C1}"]
    assert c1_finding.startswith("shortcut check flags ")
    assert "less the 2 a reporting query is anchored in" in c1_finding
    c2_finding = finding_by_cell[f"{CORPUS_ID}/POINT_LOOKUP/{RUNG_SIZE}/{C2}"]
    assert c2_finding == "the rung holds 1 alert(s) from suricata"


def test_an_arm_that_is_not_a_control_is_refused_before_the_rung_is_read(
    composition: Composition,
) -> None:
    plan = replace(PLAN, arms=(*PLAN.arms, ArmSweep("a1_bm25", ({},))))
    sink = InMemoryResultSink()

    with pytest.raises(UnknownArmError, match="a1_bm25"):
        control_run(composition, sink).run(plan)

    assert sink.verdict_table_names == ()


def test_a_control_planned_with_several_configurations_is_refused(
    composition: Composition,
) -> None:
    plan = replace(PLAN, arms=(ArmSweep(C2, (C2_OPTIONS, {"alert_source_systems": "zeek"})),))

    with pytest.raises(SelectionSplitViolationError, match="nothing can select among the 2"):
        control_run(composition, InMemoryResultSink()).run(plan)


def test_a_cell_of_nothing_but_attacks_is_refused_before_any_control_answers(
    composition: Composition,
) -> None:
    queries = (QUERIES[0], QUERIES[1])
    sink = InMemoryResultSink()

    with pytest.raises(InvalidConfigurationError, match=f"{CORPUS_ID}/POINT_LOOKUP/12: every"):
        control_run(composition, sink, queries=queries).run(PLAN)

    assert sink.verdict_table_names == ()


def test_every_committed_plan_naming_a_control_can_build_it(
    composition: Composition, config_directory: Path
) -> None:
    dependencies = ControlDependencies(
        protocol=composition.protocol,
        event_store=store_holding_the_rung(),
        clock=SystemClock(),
        new_classifier=FakeClassifier,
    )
    controls_in_plans = [
        arm
        for plan_path in sorted((config_directory / "sweeps").glob("*.toml"))
        for arm in read_sweep_plan(plan_path).arms
        if is_registered_control(arm.arm_id)
    ]

    assert {arm.arm_id for arm in controls_in_plans} == {C1, C2}
    for arm in controls_in_plans:
        (options,) = arm.options_to_try
        assert build_control(arm.arm_id, dependencies, options).control_id == arm.arm_id


def test_a_control_that_refuses_a_case_commits_nothing(composition: Composition) -> None:
    """A case anchored in the first window leaves C1 nothing to learn from before it."""
    queries = (*QUERIES, lookup("q4", "u1", "e1", classification=BENIGN))
    sink = InMemoryResultSink()

    with pytest.raises(InvalidConfigurationError, match="q4 is anchored in window e1"):
        control_run(composition, sink, queries=queries).run(PLAN)

    assert sink.verdict_table_names == ()


class _WholeRungArm:
    """Hands over the rung in time order, so `run verdicts` has an arm to draw cases for."""

    def __init__(
        self, dependencies: ArmDependencies, _options: Mapping[str, ProtocolValue]
    ) -> None:
        self._store = dependencies.event_store
        self._events: tuple[NormalizedEvent, ...] = ()

    @property
    def arm_id(self) -> str:
        return "a0_long_context"

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        self._events = tuple(self._store.read(corpus_slice))
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=1)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=self.arm_id,
            evidence=tuple(
                RetrievedEvidence(event.event_id, event.message, 1.0, rank)
                for rank, event in enumerate(self._events[:depth], start=1)
            ),
            retrieval_latency_ms=1.0,
            config_hash="test",
        )


@pytest.mark.usefixtures("empty_arm_registry")
def test_the_controls_answer_the_very_cases_run_verdicts_draws_for_the_cell(
    composition: Composition,
) -> None:
    """A control measured on other cases than the arms in its cell would answer other
    questions. Drawn down to four of five reporting cases, both runs answer the same four."""
    register_arm("a0_long_context")(_WholeRungArm)
    queries = (*QUERIES, lookup("q5", "u7", "e7"), lookup("q6", "u4", "e4"))
    verdict_sink = InMemoryResultSink()
    VerdictRun(
        VerdictRunDependencies(
            arms=ArmDependencies(
                protocol=composition.protocol,
                event_store=store_holding_the_rung(),
                clock=SystemClock(),
                new_lexical_index=lambda _options: (_ for _ in ()).throw(
                    InvalidConfigurationError("no lexical index here")
                ),
                new_vector_index=lambda _options: NumpyVectorIndex(),
                new_embedding_model=FakeEmbeddingModel,
                new_reranker=FakeReranker,
                new_token_counter=FakeTokenCounter,
            ),
            generator=FakeGenerator(),
            scorer=CaseScorer(),
            sink=verdict_sink,
            trail=InMemoryGenerationTrail(),
            split=split_of(queries),
            queries=queries,
            slice_by_rung_size={RUNG_SIZE: SLICE},
            reference_run=composition.reference_run,
            vocabulary=AnswerVocabulary(run_noun="run", run_ids=("r1",), step_labels=("T1110",)),
            token_counter=FakeTokenCounter(),
            prices=TokenPrices.free(),
            cases_per_cell=4,
        )
    ).run(
        replace(PLAN, arms=(ArmSweep("a0_long_context", ({},)),)),
        ClosedSelection(corpus_id=CORPUS_ID, chosen=()),
    )
    control_sink = InMemoryResultSink()

    control_run(composition, control_sink, queries=queries, cases_per_cell=4).run(PLAN)

    def case_ids_of(sink: InMemoryResultSink, arm_id: str) -> list[str]:
        rows = sink.case_outcome_rows_of(TABLE)
        return sorted(str(row["query_id"]) for row in rows if row["arm_id"] == arm_id)

    drawn = case_ids_of(verdict_sink, "a0_long_context")
    assert len(drawn) == 4
    assert case_ids_of(control_sink, C1) == drawn
    assert case_ids_of(control_sink, C2) == drawn
