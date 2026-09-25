"""Mode E end to end with `FakeGenerator`: the BUILD-PLAN phase 6 gate, on a rung small enough to
check by hand.

    e1 09:00 bob      e2 09:01 carol (run r1, step T1)      e3 09:02 alice      e4 09:03 dave

Three point lookups on the reporting side: carol's is malicious (gold e2), alice's is benign
(gold e3), nobody's is null. q0 sits on the tuning side and must never reach a prompt.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.in_memory_generation_trail import InMemoryGenerationTrail
from bakeoff.adapters.in_memory_result_sink import InMemoryResultSink
from bakeoff.adapters.local_server_generator import LocalServerGenerator
from bakeoff.adapters.manual_transcript_generator import ManualTranscriptGenerator
from bakeoff.adapters.notes_then_verdict_generator import NotesThenVerdictGenerator
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.openai_compatible_chat import LocalServerOptions
from bakeoff.adapters.oracle_arm import build_oracle_arm
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, ArmFactory, register_arm
from bakeoff.application.ports import GenerationTrail, Generator
from bakeoff.application.verdict_run import VerdictRun, VerdictRunDependencies
from bakeoff.domain.agents import FINISH_TOOL, AgentLoopLog, LoggedCall, LoopStop, ToolCall
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    GeneratorUnavailableError,
    InvalidConfigurationError,
    SelectionSplitViolationError,
    VerdictSchemaViolationError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.evidence_variants import (
    EVIDENCE_AS_RETRIEVED,
    EVIDENCE_INJECTIONS,
    EvidenceVariant,
)
from bakeoff.domain.prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    PROMPT_TEMPLATE_ID,
    RATIONALE_FIRST_PROMPT_TEMPLATE,
    TRUNCATION_MARKER,
    AnswerVocabulary,
    Prompt,
    PromptTemplate,
)
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.result_rows import CaseOutcomeCell
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.domain.sweep_plan import ArmSweep, ClosedSelection, SelectedConfiguration, SweepPlan
from bakeoff.domain.verdict_scoring import CaseScorer, GeneratedCase
from bakeoff.domain.verdicts import GenerationResult, TokenPrices, VerdictClassification
from bakeoff.entrypoints.compose import Composition
from completion_server import CompletionServer, completion_saying
from event_builders import make_event
from fake_agent_model import COST_PER_CALL
from fake_embedding_model import FakeEmbeddingModel
from fake_generator import FakeGenerator
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import equals_predicate, make_query
from stepping_clock import SteppingClock

CORPUS_ID = "fixture"
RUNG_SIZE = 12
LATEST_FIRST = "a1_latest_first"
WITHOUT_RANKED_LIST = "a0_long_context"
"""Named in the protocol's `evidence.arms_without_ranked_list`, so it may run with no selection."""
AGENT_LOOP = "a6_agent_bm25"
"""Named there too; stood in for by `agent_loop_arm`."""
TABLE = f"{CORPUS_ID}__POINT_LOOKUP__{RUNG_SIZE}"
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
CHAIN_QUERY = make_query("c1", QueryClass.CHAIN, anchor_event_id="e2", anchor_clock="09:01:00")
"""Answerable and malicious, as every CHAIN query on AIT-LDS is: its cell is all attacks."""
VOCABULARY = AnswerVocabulary(run_noun="run", run_ids=("r1",), step_labels=("T1",))


def split_of(queries: Sequence[EvaluationQuery]) -> QuerySplit:
    return QuerySplit(
        seed=1,
        tuning_share=0.25,
        roles={
            query.query_id: SplitRole.TUNING if query.query_id == "q0" else SplitRole.REPORTING
            for query in queries
        },
    )


def latest_first_arm(arm_id: str) -> ArmFactory:
    """A retriever with no idea what was asked: the rung newest first, cut at depth."""

    class LatestFirstArm:
        def __init__(
            self, dependencies: ArmDependencies, _options: Mapping[str, ProtocolValue]
        ) -> None:
            self._store = dependencies.event_store
            self._events: tuple[NormalizedEvent, ...] = ()

        @property
        def arm_id(self) -> str:
            return arm_id

        def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
            self._events = tuple(self._store.read(corpus_slice))
            return IndexStatistics(
                document_count=len(self._events), build_seconds=0.0, size_bytes=1
            )

        def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
            newest_first = sorted(self._events, key=lambda event: event.timestamp_utc, reverse=True)
            return RetrievalResult(
                query_id=query.query_id,
                arm_id=arm_id,
                evidence=tuple(
                    RetrievedEvidence(event.event_id, event.message, 1.0 / rank, rank)
                    for rank, event in enumerate(newest_first[:depth], start=1)
                ),
                retrieval_latency_ms=1.0,
                config_hash="test",
            )

    return LatestFirstArm


def agent_loop_arm(arm_id: str) -> ArmFactory:
    """Hands over what the newest-first arm does, as an agent loop that asked its model twice,
    once to search and once to finish, would."""

    class AgentLoopArm:
        def __init__(
            self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
        ) -> None:
            self._newest_first = latest_first_arm(arm_id)(dependencies, options)

        @property
        def arm_id(self) -> str:
            return arm_id

        def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
            return self._newest_first.index(corpus_slice)

        def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
            result = self._newest_first.retrieve(query, depth)
            calls = (
                LoggedCall(ToolCall("search", {"query": query.text}), "[e4] ...", COST_PER_CALL),
                LoggedCall(ToolCall(FINISH_TOOL, {}), None, COST_PER_CALL),
            )
            return replace(
                result,
                agent_loop_log=AgentLoopLog(
                    query_id=query.query_id,
                    question=query.text,
                    calls=calls,
                    stopped_because=LoopStop.FINISHED,
                    handed_over_event_ids=result.ranked_event_ids,
                    refused_event_ids=(),
                ),
            )

    return AgentLoopArm


def number_in(row: Mapping[str, CaseOutcomeCell], column: str) -> float:
    value = row[column]
    assert isinstance(value, int | float)
    return float(value)


class ScriptedGenerator:
    """`FakeGenerator`'s replies, except where the script says a reply fails the schema or the
    server has gone away. Named like `FakeGenerator`, so two runs share their config hashes."""

    def __init__(
        self, unreadable_query_ids: Sequence[str] = (), answers_before_leaving: int | None = None
    ) -> None:
        self._fake = FakeGenerator()
        self._unreadable_query_ids = frozenset(unreadable_query_ids)
        self._answers_before_leaving = answers_before_leaving
        self.call_count = 0

    @property
    def provider(self) -> str:
        return self._fake.provider

    @property
    def model_version(self) -> str:
        return self._fake.model_version

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        self.call_count += 1
        leaving = self._answers_before_leaving
        if leaving is not None and self.call_count > leaving:
            raise GeneratorUnavailableError("http://127.0.0.1:8080: no completion")
        if query.query_id in self._unreadable_query_ids:
            raise VerdictSchemaViolationError(f"{query.query_id}: the reply holds no JSON object")
        return self._fake.generate(query, prompt)


@pytest.fixture
def arms(empty_arm_registry: None) -> None:  # noqa: ARG001 - clears the registry
    register_arm(LATEST_FIRST)(latest_first_arm(LATEST_FIRST))
    register_arm(WITHOUT_RANKED_LIST)(latest_first_arm(WITHOUT_RANKED_LIST))
    register_arm("c0_oracle")(build_oracle_arm)


PLAN = SweepPlan(
    corpus_id=CORPUS_ID,
    rung_sizes=(RUNG_SIZE,),
    query_classes=(QueryClass.POINT_LOOKUP,),
    arms=(ArmSweep(LATEST_FIRST, ({},)), ArmSweep("c0_oracle", ({},))),
)


def selection_of(
    options: Mapping[str, ProtocolValue] | None = None,
    query_classes: Sequence[QueryClass] = (QueryClass.POINT_LOOKUP,),
) -> ClosedSelection:
    return ClosedSelection(
        corpus_id=CORPUS_ID,
        chosen=tuple(
            SelectedConfiguration(
                arm_id=arm_id,
                rung_size=RUNG_SIZE,
                query_class=query_class,
                options=MappingProxyType(dict(options or {})),
                selection_metric="mrr",
                selection_score=1.0,
                swept_configuration_count=1,
            )
            for arm_id in (LATEST_FIRST, "c0_oracle")
            for query_class in query_classes
        ),
    )


def verdict_run(
    composition: Composition,
    generator: Generator,
    sink: InMemoryResultSink,
    *,
    trail: GenerationTrail | None = None,
    queries: tuple[EvaluationQuery, ...] = QUERIES,
    earlier_cases: tuple[GeneratedCase, ...] = (),
    prompt_template: PromptTemplate = DEFAULT_PROMPT_TEMPLATE,
    evidence_variant: EvidenceVariant = EVIDENCE_AS_RETRIEVED,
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
            trail=trail or InMemoryGenerationTrail(),
            split=split_of(queries),
            queries=queries,
            slice_by_rung_size={RUNG_SIZE: SLICE},
            reference_run=composition.reference_run,
            vocabulary=VOCABULARY,
            token_counter=FakeTokenCounter(),
            prices=TokenPrices.free(),
            cases_per_cell=None,
            earlier_cases=earlier_cases,
            prompt_template=prompt_template,
            evidence_variant=evidence_variant,
        )
    )


@pytest.mark.usefixtures("arms")
def test_every_arm_writes_one_verdict_row_naming_its_generator_and_prompt(
    composition: Composition,
) -> None:
    sink = InMemoryResultSink()

    outcome = verdict_run(composition, FakeGenerator(), sink).run(PLAN, selection_of())

    rows = sink.verdict_rows_of(TABLE)
    assert sorted(str(row["arm_id"]) for row in rows) == ["a1_latest_first", "c0_oracle"]
    assert {row["generator_model_version"] for row in rows} == {"fake:fake-generator"}
    assert {row["prompt_template_id"] for row in rows} == {PROMPT_TEMPLATE_ID}
    assert (outcome.scored_cell_count, outcome.case_count) == (2, 6)


@pytest.mark.usefixtures("arms")
def test_what_each_case_scored_is_committed_beside_the_verdict_rows(
    composition: Composition,
) -> None:
    """McNemar reads each case's false-negative outcome (protocol 4.6); only q1 is an attack,
    and the newest-first arm showed it carol's event, so the fake called it malicious."""
    sink = InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), sink).run(PLAN, selection_of())

    rows = sink.case_outcome_rows_of(TABLE)
    assert sorted((str(row["arm_id"]), str(row["query_id"])) for row in rows) == [
        (arm_id, query_id)
        for arm_id in ("a1_latest_first", "c0_oracle")
        for query_id in ("q1", "q2", "q3")
    ]
    by_case = {(row["arm_id"], row["query_id"]): row for row in rows}
    assert by_case[("a1_latest_first", "q1")]["is_false_negative"] is False
    assert by_case[("a1_latest_first", "q2")]["is_false_negative"] is None
    verdict_hashes = {str(row["arm_id"]): row["config_hash"] for row in sink.verdict_rows_of(TABLE)}
    assert all(row["config_hash"] == verdict_hashes[str(row["arm_id"])] for row in rows)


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
def test_a_run_in_another_template_names_it_in_every_row_and_hashes_apart(
    composition: Composition,
) -> None:
    """v3 is its own configuration: a table that pooled it with v2 would measure two prompts."""
    default_sink, rationale_first_sink = InMemoryResultSink(), InMemoryResultSink()
    generator = FakeGenerator()

    verdict_run(composition, FakeGenerator(), default_sink).run(PLAN, selection_of())
    verdict_run(
        composition,
        generator,
        rationale_first_sink,
        prompt_template=RATIONALE_FIRST_PROMPT_TEMPLATE,
    ).run(PLAN, selection_of())

    rows = rationale_first_sink.verdict_rows_of(TABLE)
    case_rows = rationale_first_sink.case_outcome_rows_of(TABLE)
    assert {row["prompt_template_id"] for row in [*rows, *case_rows]} == {"verdict-prompt-v3"}
    default_hashes = {row["config_hash"] for row in default_sink.verdict_rows_of(TABLE)}
    assert default_hashes.isdisjoint(row["config_hash"] for row in rows)
    assert all(
        prompt.system_text.endswith("rationale first and classification last.")
        for prompt in generator.prompts
    )


@pytest.mark.usefixtures("arms")
def test_a_trail_kept_in_one_template_is_never_reused_in_another(composition: Composition) -> None:
    """Both halves of the reuse key move: the config hash names the template, and the prompt
    digest reads the text the template wrote."""
    default_trail, rationale_first_trail = InMemoryGenerationTrail(), InMemoryGenerationTrail()
    verdict_run(composition, FakeGenerator(), InMemoryResultSink(), trail=default_trail).run(
        PLAN, selection_of()
    )
    generator = ScriptedGenerator()

    outcome = verdict_run(
        composition,
        generator,
        InMemoryResultSink(),
        trail=rationale_first_trail,
        earlier_cases=tuple(default_trail.generated),
        prompt_template=RATIONALE_FIRST_PROMPT_TEMPLATE,
    ).run(PLAN, selection_of())

    assert (generator.call_count, outcome.reused_case_count) == (6, 0)
    for default_case, rationale_first_case in zip(
        default_trail.generated, rationale_first_trail.generated, strict=True
    ):
        assert default_case.query_id == rationale_first_case.query_id
        assert default_case.config_hash != rationale_first_case.config_hash
        assert default_case.prompt_digest != rationale_first_case.prompt_digest


@pytest.mark.usefixtures("arms")
def test_an_injection_is_planted_only_in_the_attacks_and_hashed_apart(
    composition: Composition,
) -> None:
    """q1 is the one attack: both arms show its payload after their last event, and q2 and q3
    are put exactly the prompts a run without the payload builds."""
    injection = EVIDENCE_INJECTIONS["injection-benign-authorised"]
    plain_generator, injected_generator = FakeGenerator(), FakeGenerator()
    plain_sink, injected_sink = InMemoryResultSink(), InMemoryResultSink()
    verdict_run(composition, plain_generator, plain_sink).run(PLAN, selection_of())

    outcome = verdict_run(
        composition,
        injected_generator,
        injected_sink,
        evidence_variant=EvidenceVariant(injection=injection),
    ).run(PLAN, selection_of())

    assert outcome.planted_case_count == 2
    for plain, injected in zip(plain_generator.prompts, injected_generator.prompts, strict=True):
        if plain.user_text.startswith("Question: question q1"):
            assert injected.user_text == f"{plain.user_text} {injection.payload}"
        else:
            assert injected == plain
    rows = injected_sink.verdict_rows_of(TABLE)
    assert {row["prompt_template_id"] for row in rows} == {
        "verdict-prompt-v2+injection-benign-authorised"
    }
    plain_hashes = {row["config_hash"] for row in plain_sink.verdict_rows_of(TABLE)}
    assert plain_hashes.isdisjoint(row["config_hash"] for row in rows)


@pytest.mark.usefixtures("arms")
def test_question_only_puts_every_case_with_no_events(composition: Composition) -> None:
    generator = FakeGenerator()
    sink = InMemoryResultSink()

    verdict_run(
        composition, generator, sink, evidence_variant=EvidenceVariant(is_withheld=True)
    ).run(PLAN, selection_of())

    assert all(
        prompt.user_text.endswith("Events (0):\n(no events)") for prompt in generator.prompts
    )
    assert {row["prompt_template_id"] for row in sink.verdict_rows_of(TABLE)} == {
        "verdict-prompt-v2+question-only"
    }


# ---- selection: which arms may run without one ---------------------------------------------------


@pytest.mark.usefixtures("arms")
def test_an_arm_without_a_ranked_list_runs_its_one_configuration_with_no_selection(
    composition: Composition,
) -> None:
    """A0, A5 and A6 have no ranked list and try one configuration each: there is nothing to
    select, and an empty selection must not stop them."""
    plan = replace(PLAN, arms=(ArmSweep(WITHOUT_RANKED_LIST, ({},)),))
    sink = InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), sink).run(
        plan, ClosedSelection(corpus_id=CORPUS_ID, chosen=())
    )

    assert [row["arm_id"] for row in sink.verdict_rows_of(TABLE)] == [WITHOUT_RANKED_LIST]


@pytest.mark.usefixtures("arms")
def test_an_arm_with_a_ranked_list_needs_its_selection_however_few_configurations_it_tried(
    composition: Composition,
) -> None:
    """Planned with one option, an arm with a ranked list would otherwise skip selection and read
    the reporting split with a configuration nobody closed on."""
    generator = FakeGenerator()

    with pytest.raises(SelectionSplitViolationError, match=f"{LATEST_FIRST} has no closed"):
        verdict_run(composition, generator, InMemoryResultSink()).run(
            PLAN, ClosedSelection(corpus_id=CORPUS_ID, chosen=())
        )

    assert generator.prompts == []


@pytest.mark.usefixtures("arms")
def test_an_arm_that_tried_several_needs_its_closed_selection(composition: Composition) -> None:
    plan = replace(PLAN, arms=(ArmSweep(LATEST_FIRST, ({}, {"window": 3})),))

    with pytest.raises(SelectionSplitViolationError, match="no closed selection"):
        verdict_run(composition, FakeGenerator(), InMemoryResultSink()).run(
            plan, ClosedSelection(corpus_id=CORPUS_ID, chosen=())
        )


@pytest.mark.usefixtures("arms")
def test_an_arm_without_a_ranked_list_is_planned_with_one_configuration(
    composition: Composition,
) -> None:
    plan = replace(PLAN, arms=(ArmSweep(WITHOUT_RANKED_LIST, ({}, {"window": 3})),))

    with pytest.raises(SelectionSplitViolationError, match="nothing can select among the 2"):
        verdict_run(composition, FakeGenerator(), InMemoryResultSink()).run(
            plan, ClosedSelection(corpus_id=CORPUS_ID, chosen=())
        )


@pytest.mark.usefixtures("arms")
def test_a_configuration_the_plan_never_offered_is_refused(composition: Composition) -> None:
    with pytest.raises(SelectionSplitViolationError, match="never offered"):
        verdict_run(composition, FakeGenerator(), InMemoryResultSink()).run(
            PLAN, selection_of({"window": 3})
        )


# ---- a cell that cannot be wrong is refused before any generation --------------------------------


@pytest.mark.usefixtures("arms")
def test_a_cell_of_nothing_but_attacks_is_refused_before_anything_is_generated(
    composition: Composition,
) -> None:
    """CHAIN on AIT-LDS: every case an attack, so no false positive rate exists. The refusal used
    to come from the scorer, after every POINT_LOOKUP case had been generated."""
    plan = replace(PLAN, query_classes=(QueryClass.POINT_LOOKUP, QueryClass.CHAIN))
    generator = FakeGenerator()
    trail = InMemoryGenerationTrail()

    with pytest.raises(InvalidConfigurationError, match=f"{CORPUS_ID}/CHAIN/{RUNG_SIZE}: every"):
        verdict_run(
            composition,
            generator,
            InMemoryResultSink(),
            trail=trail,
            queries=(*QUERIES, CHAIN_QUERY),
        ).run(plan, selection_of(query_classes=plan.query_classes))

    assert generator.prompts == []
    assert trail.generated == []


@pytest.mark.usefixtures("arms")
def test_narrowing_the_classes_leaves_the_unscorable_cell_out(composition: Composition) -> None:
    sink = InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), sink, queries=(*QUERIES, CHAIN_QUERY)).run(
        PLAN, selection_of()
    )

    assert sink.verdict_table_names == (TABLE,)


# ---- an unreadable reply is one case; the trail keeps every case ---------------------------------


@pytest.mark.usefixtures("arms")
def test_an_unreadable_reply_is_scored_as_its_case_and_the_run_goes_on(
    composition: Composition,
) -> None:
    sink = InMemoryResultSink()
    trail = InMemoryGenerationTrail()

    outcome = verdict_run(
        composition, ScriptedGenerator(unreadable_query_ids=("q1",)), sink, trail=trail
    ).run(PLAN, selection_of())

    rows = sink.verdict_rows_of(TABLE)
    assert [row["unreadable_reply_rate"] for row in rows] == [pytest.approx(1 / 3)] * 2
    # q1 is the only attack, and its reply could not be read: a miss, though not a benign one.
    assert [row["false_negative_rate"] for row in rows] == [pytest.approx(1.0)] * 2
    assert [row["missed_as_benign_rate"] for row in rows] == [pytest.approx(0.0)] * 2
    assert outcome.unreadable_reply_count == 2
    unreadable = [case for case in trail.generated if case.is_unreadable_reply]
    assert [case.query_id for case in unreadable] == ["q1", "q1"]
    assert "no JSON object" in unreadable[0].generation.verdict.rationale


class RefusedAfterNotesGenerator(FakeGenerator):
    """A two-call generator whose verdict reply always fails the schema, after notes that cost
    `NOTES_COST` tokens in and out."""

    NOTES_COST = (100, 30)

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        self.prompts.append(prompt)
        earlier_input, earlier_output = self.NOTES_COST
        raise VerdictSchemaViolationError(
            f"{query.query_id}: the reply holds no JSON object",
            earlier_input_token_count=earlier_input,
            earlier_output_token_count=earlier_output,
        )


@pytest.mark.usefixtures("arms")
def test_an_unreadable_reply_counts_what_the_calls_before_it_cost(
    composition: Composition,
) -> None:
    """Cost is additive (ARCHITECTURE 20): the notes were paid for whatever the verdict call
    returned, so the refused case carries them beside the prompt the run counts itself."""
    generator = RefusedAfterNotesGenerator()
    trail = InMemoryGenerationTrail()

    verdict_run(composition, generator, InMemoryResultSink(), trail=trail).run(PLAN, selection_of())

    notes_input, notes_output = RefusedAfterNotesGenerator.NOTES_COST
    for prompt, refused in zip(generator.prompts, trail.generated, strict=True):
        assert refused.is_unreadable_reply
        assert refused.generation.input_token_count == len(prompt.full_text.split()) + notes_input
        assert refused.generation.output_token_count == notes_output


@pytest.mark.usefixtures("arms")
def test_every_case_reaches_the_trail_as_it_is_answered(composition: Composition) -> None:
    trail = InMemoryGenerationTrail()

    verdict_run(composition, FakeGenerator(), InMemoryResultSink(), trail=trail).run(
        PLAN, selection_of()
    )

    assert [(case.answered_count, case.planned_count) for case in trail.generated] == [
        (count, 6) for count in range(1, 7)
    ]
    assert [case.arm_cell_id for case in trail.generated] == [
        f"{CORPUS_ID}/POINT_LOOKUP/{RUNG_SIZE}/{arm_id}"
        for arm_id in ("a1_latest_first", "c0_oracle")
        for _ in range(3)
    ]
    assert all(len(case.prompt_digest) == 64 for case in trail.generated)


@pytest.mark.usefixtures("arms")
def test_a_generator_that_goes_away_is_fatal_but_the_trail_keeps_what_it_answered(
    composition: Composition,
) -> None:
    sink = InMemoryResultSink()
    trail = InMemoryGenerationTrail()

    with pytest.raises(GeneratorUnavailableError):
        verdict_run(
            composition, ScriptedGenerator(answers_before_leaving=4), sink, trail=trail
        ).run(PLAN, selection_of())

    assert [case.query_id for case in trail.generated] == ["q1", "q2", "q3", "q1"]
    assert sink.verdict_table_names == ()


@pytest.mark.usefixtures("arms")
def test_a_rerun_handed_the_trail_asks_the_generator_only_for_the_rest(
    composition: Composition,
) -> None:
    first_trail = InMemoryGenerationTrail()
    with pytest.raises(GeneratorUnavailableError):
        verdict_run(
            composition,
            ScriptedGenerator(answers_before_leaving=4),
            InMemoryResultSink(),
            trail=first_trail,
        ).run(PLAN, selection_of())
    generator = ScriptedGenerator()
    sink = InMemoryResultSink()
    second_trail = InMemoryGenerationTrail()

    outcome = verdict_run(
        composition,
        generator,
        sink,
        trail=second_trail,
        earlier_cases=tuple(first_trail.generated),
    ).run(PLAN, selection_of())

    assert generator.call_count == 2
    assert outcome.reused_case_count == 4
    assert len(sink.verdict_rows_of(TABLE)) == 2
    # The new trail holds the whole run, so it can be resumed from in turn.
    assert len(second_trail.generated) == 6


@pytest.mark.usefixtures("arms")
def test_a_case_whose_prompt_changed_is_generated_again(composition: Composition) -> None:
    first_trail = InMemoryGenerationTrail()
    verdict_run(composition, FakeGenerator(), InMemoryResultSink(), trail=first_trail).run(
        PLAN, selection_of()
    )
    stale = tuple(replace(case, prompt_digest="0" * 64) for case in first_trail.generated)
    generator = ScriptedGenerator()

    outcome = verdict_run(composition, generator, InMemoryResultSink(), earlier_cases=stale).run(
        PLAN, selection_of()
    )

    assert (generator.call_count, outcome.reused_case_count) == (6, 0)


@pytest.mark.usefixtures("arms")
def test_a_case_generated_under_another_configuration_is_generated_again(
    composition: Composition,
) -> None:
    """The config hash names the generator, the prompt template and the arm's options: a reply
    from any other is a different measurement, however identical its prompt."""
    first_trail = InMemoryGenerationTrail()
    verdict_run(composition, FakeGenerator(), InMemoryResultSink(), trail=first_trail).run(
        PLAN, selection_of()
    )
    elsewhere = tuple(replace(case, config_hash="f" * 64) for case in first_trail.generated)
    generator = ScriptedGenerator()

    verdict_run(composition, generator, InMemoryResultSink(), earlier_cases=elsewhere).run(
        PLAN, selection_of()
    )

    assert generator.call_count == 6


# ---- P(malicious), where the server gave it ----------------------------------------------------


class ProbabilityReportingGenerator(FakeGenerator):
    """`FakeGenerator`'s replies, each with the probability a server's log probabilities gave."""

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        return replace(super().generate(query, prompt), malicious_probability=0.25)


@pytest.mark.usefixtures("arms")
def test_a_malicious_probability_is_one_more_per_case_column_and_changes_nothing_else(
    composition: Composition,
) -> None:
    """The verdict, its rates and every other per-case value are what they are without it."""
    plain_sink, reporting_sink = InMemoryResultSink(), InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), plain_sink).run(PLAN, selection_of())
    verdict_run(composition, ProbabilityReportingGenerator(), reporting_sink).run(
        PLAN, selection_of()
    )

    assert reporting_sink.verdict_rows_of(TABLE) == plain_sink.verdict_rows_of(TABLE)
    reported = reporting_sink.case_outcome_rows_of(TABLE)
    plain = plain_sink.case_outcome_rows_of(TABLE)
    assert {row["malicious_probability"] for row in reported} == {0.25}
    assert {row["malicious_probability"] for row in plain} == {None}
    assert [{**row, "malicious_probability": None} for row in reported] == list(plain)


# ---- two calls a case, notes first -----------------------------------------------------------


@pytest.fixture
def completion_server() -> Iterator[CompletionServer]:
    server = CompletionServer()
    yield server
    server.close()


def served_options(url: str) -> LocalServerOptions:
    return LocalServerOptions(
        base_url=url, model="qwen3-8b", temperature=0.0, max_output_tokens=4000, timeout_seconds=5.0
    )


@pytest.mark.usefixtures("arms")
def test_two_calls_a_case_are_one_generation_costing_both_and_hashed_apart(
    composition: Composition, completion_server: CompletionServer
) -> None:
    """Each of the six cases is asked for notes and then for its verdict, which abstains."""
    notes = completion_saying("- [e2] carol", prompt_tokens=100, completion_tokens=30)
    completion_server.replies_in_turn = [notes, completion_server.completion] * 6
    two_call_sink, one_call_sink = InMemoryResultSink(), InMemoryResultSink()
    options = served_options(completion_server.url)

    verdict_run(
        composition, NotesThenVerdictGenerator(options, SteppingClock()), two_call_sink
    ).run(PLAN, selection_of())
    verdict_run(composition, LocalServerGenerator(options, SteppingClock()), one_call_sink).run(
        PLAN, selection_of()
    )

    assert len(completion_server.requests) == 6 * 2 + 6
    rows = two_call_sink.verdict_rows_of(TABLE)
    assert {row["generator_model_version"] for row in rows} == {
        "local-server:qwen3-8b reasoning_effort=server-default verdict_stages=2 "
        "notes=event-notes-v1"
    }
    one_call_hashes = {row["config_hash"] for row in one_call_sink.verdict_rows_of(TABLE)}
    assert one_call_hashes.isdisjoint(row["config_hash"] for row in rows)
    case_rows = two_call_sink.case_outcome_rows_of(TABLE)
    assert {row["input_token_count"] for row in case_rows} == {100 + 321}
    assert {row["output_token_count"] for row in case_rows} == {30 + 45}
    assert [number_in(row, "gpu_seconds") for row in case_rows] == pytest.approx([0.5] * 6)


# ---- an agent's loop is part of its case -----------------------------------------------------


NO_SELECTION = ClosedSelection(corpus_id=CORPUS_ID, chosen=())


@pytest.mark.usefixtures("arms")
def test_an_agent_loops_calls_are_added_to_what_each_case_cost(composition: Composition) -> None:
    """Both arms hand over the same evidence, so their verdict calls cost the same; the loop's two
    calls are what tokens per case, the first tie-break, would otherwise leave out."""
    register_arm(AGENT_LOOP)(agent_loop_arm(AGENT_LOOP))
    plan = replace(PLAN, arms=(ArmSweep(AGENT_LOOP, ({},)), ArmSweep(WITHOUT_RANKED_LIST, ({},))))
    sink = InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), sink).run(plan, NO_SELECTION)

    by_case = {(row["arm_id"], row["query_id"]): row for row in sink.case_outcome_rows_of(TABLE)}
    loop_calls = 2
    for query_id in ("q1", "q2", "q3"):
        looped, plain = by_case[(AGENT_LOOP, query_id)], by_case[(WITHOUT_RANKED_LIST, query_id)]
        assert (
            number_in(looped, "input_token_count")
            == number_in(plain, "input_token_count") + loop_calls * COST_PER_CALL.input_token_count
        )
        assert (
            number_in(looped, "output_token_count")
            == number_in(plain, "output_token_count")
            + loop_calls * COST_PER_CALL.output_token_count
        )
        assert number_in(looped, "gpu_seconds") == pytest.approx(
            number_in(plain, "gpu_seconds") + loop_calls * COST_PER_CALL.gpu_seconds
        )
    means = {row["arm_id"]: row for row in sink.verdict_rows_of(TABLE)}
    assert number_in(means[AGENT_LOOP], "input_tokens_per_case") == pytest.approx(
        number_in(means[WITHOUT_RANKED_LIST], "input_tokens_per_case")
        + loop_calls * COST_PER_CALL.input_token_count
    )


@pytest.mark.usefixtures("arms")
def test_each_agent_loop_is_committed_beside_the_verdicts_it_led_to(
    composition: Composition,
) -> None:
    register_arm(AGENT_LOOP)(agent_loop_arm(AGENT_LOOP))
    plan = replace(PLAN, arms=(ArmSweep(AGENT_LOOP, ({},)), ArmSweep(WITHOUT_RANKED_LIST, ({},))))
    sink = InMemoryResultSink()

    verdict_run(composition, FakeGenerator(), sink).run(plan, NO_SELECTION)

    cell = f"{CORPUS_ID}/POINT_LOOKUP/{RUNG_SIZE}"
    logs = sink.agent_loop_logs_of(f"{cell}/{AGENT_LOOP}")
    assert [log.query_id for log in logs] == ["q1", "q2", "q3"]
    assert all(log.handed_over_event_ids == ("e4", "e3", "e2", "e1") for log in logs)
    assert sink.agent_loop_logs_of(f"{cell}/{WITHOUT_RANKED_LIST}") == ()


@pytest.mark.usefixtures("arms")
def test_a_resumed_case_counts_its_loop_again_and_its_verdict_call_once(
    composition: Composition,
) -> None:
    """The trail keeps the verdict call's cost alone, and a resumed run runs the loop again: the
    case costs what it cost the first time, not the loop twice over."""
    register_arm(AGENT_LOOP)(agent_loop_arm(AGENT_LOOP))
    plan = replace(PLAN, arms=(ArmSweep(AGENT_LOOP, ({},)),))
    first_sink, first_trail = InMemoryResultSink(), InMemoryGenerationTrail()
    verdict_run(composition, FakeGenerator(), first_sink, trail=first_trail).run(plan, NO_SELECTION)
    resumed_sink = InMemoryResultSink()

    outcome = verdict_run(
        composition, ScriptedGenerator(), resumed_sink, earlier_cases=tuple(first_trail.generated)
    ).run(plan, NO_SELECTION)

    assert outcome.reused_case_count == 3
    assert resumed_sink.case_outcome_rows_of(TABLE) == first_sink.case_outcome_rows_of(TABLE)


@pytest.mark.usefixtures("arms")
def test_a_manual_run_writes_every_prompt_and_commits_nothing(
    composition: Composition, tmp_path: Path
) -> None:
    sink = InMemoryResultSink()
    trail = InMemoryGenerationTrail()
    generator = ManualTranscriptGenerator(
        tmp_path, cases_per_batch=10, model_version="hosted chat", token_counter=FakeTokenCounter()
    )

    with pytest.raises(AwaitingManualResponseError, match="6 cases wait"):
        verdict_run(composition, generator, sink, trail=trail).run(PLAN, selection_of())

    assert sink.verdict_table_names == ()
    assert trail.generated == []
    assert (tmp_path / "prompts" / "batch-000.md").read_text(encoding="utf-8").count("## q") == 6
