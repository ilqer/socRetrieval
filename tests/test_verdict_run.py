"""Mode E end to end with `FakeGenerator`: the BUILD-PLAN phase 6 gate, on a rung small enough to
check by hand.

    e1 09:00 bob      e2 09:01 carol (run r1, step T1)      e3 09:02 alice      e4 09:03 dave

Three point lookups on the reporting side: carol's is malicious (gold e2), alice's is benign
(gold e3), nobody's is null. q0 sits on the tuning side and must never reach a prompt.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.in_memory_result_sink import InMemoryResultSink
from bakeoff.adapters.manual_transcript_generator import ManualTranscriptGenerator
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.oracle_arm import build_oracle_arm
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import Generator
from bakeoff.application.verdict_run import VerdictRun, VerdictRunDependencies
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    InvalidConfigurationError,
    SelectionSplitViolationError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.prompts import PROMPT_TEMPLATE_ID, TRUNCATION_MARKER, AnswerVocabulary
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.domain.sweep_plan import ArmSweep, ClosedSelection, SelectedConfiguration, SweepPlan
from bakeoff.domain.verdict_scoring import CaseScorer
from bakeoff.domain.verdicts import TokenPrices, VerdictClassification
from bakeoff.entrypoints.compose import Composition
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
from fake_generator import FakeGenerator
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import equals_predicate, make_query

CORPUS_ID = "fixture"
RUNG_SIZE = 12
LATEST_FIRST = "a1_latest_first"
LONG_MESSAGE = " ".join(f"word{index}" for index in range(700))

EVENTS = (
    make_event("e1", "09:00:00", user="bob"),
    make_event("e2", "09:01:00", user="carol", run_id="r1", step_label="T1", message=LONG_MESSAGE),
    make_event("e3", "09:02:00", user="alice"),
    make_event("e4", "09:03:00", user="dave"),
)
SLICE = CorpusSlice(
    corpus_id=CORPUS_ID, rung_size=RUNG_SIZE, subsample_seed=1, manifest_hash="abc", event_count=4
)
BENIGN = VerdictClassification.BENIGN
QUERIES = (
    make_query("q0", predicate=equals_predicate("user_name", "bob"), classification=BENIGN),
    make_query("q1", predicate=equals_predicate("user_name", "carol")),
    make_query("q2", predicate=equals_predicate("user_name", "alice"), classification=BENIGN),
    make_query(
        "q3",
        predicate=equals_predicate("user_name", "nobody"),
        classification=BENIGN,
        should_abstain=True,
    ),
)
SPLIT = QuerySplit(
    seed=1,
    tuning_share=0.25,
    roles={
        query.query_id: SplitRole.TUNING if query.query_id == "q0" else SplitRole.REPORTING
        for query in QUERIES
    },
)
VOCABULARY = AnswerVocabulary(run_noun="run", run_ids=("r1",), step_labels=("T1",))


class LatestFirstArm:
    """Returns the rung newest first, cut at depth: a retriever with no idea what was asked."""

    def __init__(
        self, dependencies: ArmDependencies, _options: Mapping[str, ProtocolValue]
    ) -> None:
        self._store = dependencies.event_store
        self._events: tuple[NormalizedEvent, ...] = ()

    @property
    def arm_id(self) -> str:
        return LATEST_FIRST

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        self._events = tuple(self._store.read(corpus_slice))
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=1)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        newest_first = sorted(self._events, key=lambda event: event.timestamp_utc, reverse=True)
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=LATEST_FIRST,
            evidence=tuple(
                RetrievedEvidence(event.event_id, event.message, 1.0 / rank, rank)
                for rank, event in enumerate(newest_first[:depth], start=1)
            ),
            retrieval_latency_ms=1.0,
            config_hash="test",
        )


@pytest.fixture
def arms(empty_arm_registry: None) -> None:  # noqa: ARG001 - clears the registry
    register_arm(LATEST_FIRST)(LatestFirstArm)
    register_arm("c0_oracle")(build_oracle_arm)


PLAN = SweepPlan(
    corpus_id=CORPUS_ID,
    rung_sizes=(RUNG_SIZE,),
    query_classes=(QueryClass.POINT_LOOKUP,),
    arms=(ArmSweep(LATEST_FIRST, ({},)), ArmSweep("c0_oracle", ({},))),
)


def selection_of(options: Mapping[str, ProtocolValue] | None = None) -> ClosedSelection:
    return ClosedSelection(
        corpus_id=CORPUS_ID,
        chosen=tuple(
            SelectedConfiguration(
                arm_id=arm_id,
                rung_size=RUNG_SIZE,
                query_class=QueryClass.POINT_LOOKUP,
                options=MappingProxyType(dict(options or {})),
                selection_metric="mrr",
                selection_score=1.0,
                swept_configuration_count=1,
            )
            for arm_id in (LATEST_FIRST, "c0_oracle")
        ),
    )


def verdict_run(
    composition: Composition, generator: Generator, sink: InMemoryResultSink
) -> VerdictRun:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return VerdictRun(
        VerdictRunDependencies(
            arms=ArmDependencies(
                protocol=composition.protocol,
                event_store=store,
                clock=SystemClock(),
                new_lexical_index=lambda _options: (_ for _ in ()).throw(
                    InvalidConfigurationError("no lexical index here")
                ),
                new_vector_index=lambda _options: NumpyVectorIndex(),
                new_embedding_model=FakeEmbeddingModel,
                new_reranker=FakeReranker,
                new_token_counter=FakeTokenCounter,
            ),
            generator=generator,
            scorer=CaseScorer(),
            sink=sink,
            split=SPLIT,
            queries=QUERIES,
            slice_by_rung_size={RUNG_SIZE: SLICE},
            reference_run=composition.reference_run,
            vocabulary=VOCABULARY,
            token_counter=FakeTokenCounter(),
            prices=TokenPrices.free(),
            cases_per_cell=None,
        )
    )


@pytest.mark.usefixtures("arms")
def test_every_arm_writes_one_verdict_row_naming_its_generator_and_prompt(
    composition: Composition,
) -> None:
    sink = InMemoryResultSink()

    outcome = verdict_run(composition, FakeGenerator(), sink).run(PLAN, selection_of())

    rows = sink.verdict_rows_of(f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}")
    assert sorted(str(row["arm_id"]) for row in rows) == ["a1_latest_first", "c0_oracle"]
    assert {row["generator_model_version"] for row in rows} == {"fake:fake-generator"}
    assert {row["prompt_template_id"] for row in rows} == {PROMPT_TEMPLATE_ID}
    assert (outcome.scored_cell_count, outcome.case_count) == (2, 6)


@pytest.mark.usefixtures("arms")
def test_only_the_reporting_split_reaches_a_prompt(composition: Composition) -> None:
    generator = FakeGenerator()

    verdict_run(composition, generator, InMemoryResultSink()).run(PLAN, selection_of())

    questions = {prompt.user_text.splitlines()[0] for prompt in generator.prompts}
    assert questions == {"Question: question q1", "Question: question q2", "Question: question q3"}


@pytest.mark.usefixtures("arms")
def test_evidence_is_cut_at_the_class_top_k_and_shown_in_time_order(
    composition: Composition,
) -> None:
    # top_k.POINT_LOOKUP is 5, so the newest-first arm hands over all four; the prompt shows them
    # oldest first (evidence.ordering), and e2 is cut to the per-event cap with its marker.
    generator = FakeGenerator()

    verdict_run(composition, generator, InMemoryResultSink()).run(PLAN, selection_of())

    first = generator.prompts[0].user_text
    shown = [line.split("]")[0].lstrip("[") for line in first.splitlines() if line.startswith("[")]
    assert shown == ["e1", "e2", "e3", "e4"]
    assert TRUNCATION_MARKER in first
    assert "word699" not in first


@pytest.mark.usefixtures("arms")
def test_an_arm_that_tried_one_configuration_needs_no_selection(composition: Composition) -> None:
    """A0, A5 and A6 each try one configuration: there is nothing to select, and an empty
    selection must not stop them."""
    sink = InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), sink).run(
        PLAN, ClosedSelection(corpus_id=CORPUS_ID, chosen=())
    )

    assert len(sink.verdict_rows_of(f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}")) == 2


@pytest.mark.usefixtures("arms")
def test_an_arm_that_tried_several_needs_its_closed_selection(composition: Composition) -> None:
    plan = SweepPlan(
        corpus_id=CORPUS_ID,
        rung_sizes=(RUNG_SIZE,),
        query_classes=(QueryClass.POINT_LOOKUP,),
        arms=(ArmSweep(LATEST_FIRST, ({}, {"window": 3})),),
    )

    with pytest.raises(SelectionSplitViolationError, match="no closed selection"):
        verdict_run(composition, FakeGenerator(), InMemoryResultSink()).run(
            plan, ClosedSelection(corpus_id=CORPUS_ID, chosen=())
        )


@pytest.mark.usefixtures("arms")
def test_a_configuration_the_plan_never_offered_is_refused(composition: Composition) -> None:
    with pytest.raises(SelectionSplitViolationError, match="never offered"):
        verdict_run(composition, FakeGenerator(), InMemoryResultSink()).run(
            PLAN, selection_of({"window": 3})
        )


@pytest.mark.usefixtures("arms")
def test_a_manual_run_writes_every_prompt_and_commits_nothing(
    composition: Composition, tmp_path: Path
) -> None:
    sink = InMemoryResultSink()
    generator = ManualTranscriptGenerator(
        tmp_path, cases_per_batch=10, model_version="hosted chat", token_counter=FakeTokenCounter()
    )

    with pytest.raises(AwaitingManualResponseError, match="6 cases wait"):
        verdict_run(composition, generator, sink).run(PLAN, selection_of())

    assert sink.verdict_table_names == ()
    assert (tmp_path / "prompts" / "batch-000.md").read_text(encoding="utf-8").count("## q") == 6
