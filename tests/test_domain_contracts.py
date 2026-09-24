"""Illegal states are unconstructable rather than merely undocumented."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from bakeoff.domain.agents import AgentLoopLog, LoopStop
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import (
    NORMALISED_FIELD_NAMES,
    CorpusSlice,
    EventEntities,
    EventLabels,
    EventTemplate,
    NormalizedEvent,
)
from bakeoff.domain.metrics import (
    ChainRetrievalMetrics,
    ChainVerdictMetrics,
    PointLookupRetrievalMetrics,
    RetrievalMetrics,
    VerdictMetrics,
)
from bakeoff.domain.queries import (
    ComparisonOperator,
    EvaluationQuery,
    ExpectedOutcome,
    FieldPredicate,
    PredicateCombinator,
    PredicateCondition,
    QueryAnchor,
    QueryClass,
    QueryProvenance,
    SeedIncident,
)
from bakeoff.domain.retrieval import RetrievalResult, RetrievedEvidence
from bakeoff.domain.verdicts import Verdict, VerdictClassification

ANCHOR = QueryAnchor(event_id="auth.log#19", timestamp_utc=datetime(2026, 3, 1, 9, 47, tzinfo=UTC))
EXPECTED = ExpectedOutcome(
    classification=VerdictClassification.MALICIOUS, answer_set=(), should_abstain=False
)
AUTHORED = QueryProvenance(author="human", paraphrase_of=None, second_annotator=None)
PREDICATE = FieldPredicate(
    combinator=PredicateCombinator.ALL,
    conditions=(
        PredicateCondition(
            field_name="source_ip", operator=ComparisonOperator.EQUALS, values=("203.0.113.44",)
        ),
    ),
)
SEED = SeedIncident(run_id="r1", event_ids=("auth.log#19",), step_labels=("T1110.001",))


def _query(query_class: QueryClass, **overrides: object) -> EvaluationQuery:
    arguments: dict[str, object] = {
        "query_id": "PL-0001",
        "query_class": query_class,
        "corpus_id": "fixture",
        "minimum_rung": 1000,
        "text": "which hosts did the attacker reach?",
        "anchor": ANCHOR,
        "expected": EXPECTED,
        "provenance": AUTHORED,
        "hard_negative_ids": (),
    }
    arguments.update(overrides)
    return EvaluationQuery(**arguments)  # type: ignore[arg-type]


def test_a_point_lookup_without_a_predicate_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="predicate"):
        _query(QueryClass.POINT_LOOKUP)


def test_a_chain_without_a_seed_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="seed"):
        _query(QueryClass.CHAIN)


def test_an_empty_question_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="empty"):
        _query(QueryClass.POINT_LOOKUP, predicate=PREDICATE, text="   ")


def test_a_paraphrase_resamples_with_its_seed() -> None:
    """Counting paraphrases as independent would inflate every confidence interval."""
    seeded = _query(QueryClass.CHAIN, seed=SEED)
    paraphrase = _query(
        QueryClass.CHAIN,
        query_id="CH-0002",
        seed=SEED,
        provenance=QueryProvenance(
            author="human", paraphrase_of=seeded.query_id, second_annotator=None
        ),
    )
    assert paraphrase.cluster_id == seeded.cluster_id


def test_a_between_condition_needs_two_bounds() -> None:
    with pytest.raises(InvalidConfigurationError, match="two bounds"):
        PredicateCondition(
            field_name="timestamp_utc", operator=ComparisonOperator.BETWEEN, values=("09:00",)
        )


def test_the_field_list_is_derived_from_the_event_type() -> None:
    assert "source_ip" in NORMALISED_FIELD_NAMES
    assert "event_id" in NORMALISED_FIELD_NAMES
    assert "entities" not in NORMALISED_FIELD_NAMES
    assert "labels" not in NORMALISED_FIELD_NAMES


def test_an_event_without_a_timezone_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="timezone"):
        NormalizedEvent(
            event_id="auth.log#1",
            timestamp_utc=datetime(2026, 3, 1, 9, 0),  # noqa: DTZ001
            source_system="auth",
            severity="info",
            message="Accepted password for alice",
            raw_line="...",
            entities=EventEntities("intranet", "alice", "sshd", "10.1.0.15", "", ""),
        )


def test_absent_labels_are_the_benign_case() -> None:
    entities = EventEntities("intranet", "alice", "sshd", "10.1.0.15", "", "")
    benign = NormalizedEvent(
        event_id="auth.log#1",
        timestamp_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
        source_system="auth",
        severity="info",
        message="Accepted password for alice",
        raw_line="...",
        entities=entities,
    )
    assert not benign.is_attack_labelled
    labelled = NormalizedEvent(
        event_id="auth.log#19",
        timestamp_utc=datetime(2026, 3, 1, 9, 47, tzinfo=UTC),
        source_system="auth",
        severity="warning",
        message="Failed password for invalid user admin",
        raw_line="...",
        entities=entities,
        labels=EventLabels(run_id="r1", step_label="T1110.001"),
    )
    assert labelled.is_attack_labelled


def test_a_template_identifier_without_its_text_is_refused() -> None:
    """A render profile made of template text cannot tell a lost text from an unmined event."""
    with pytest.raises(InvalidConfigurationError, match="template"):
        NormalizedEvent(
            event_id="auth.log#1",
            timestamp_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
            source_system="auth",
            severity="info",
            message="Accepted password for alice",
            raw_line="...",
            entities=EventEntities("intranet", "alice", "sshd", "10.1.0.15", "", ""),
            template_id="t-login",
        )


def test_template_text_without_an_identifier_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="template"):
        NormalizedEvent(
            event_id="auth.log#1",
            timestamp_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
            source_system="auth",
            severity="info",
            message="Accepted password for alice",
            raw_line="...",
            entities=EventEntities("intranet", "alice", "sshd", "10.1.0.15", "", ""),
            template=EventTemplate(text="Accepted password for <*>", parameters=("alice",)),
        )


def test_the_template_is_not_a_field_a_predicate_may_name() -> None:
    """It is structural, like entities and labels: persisting it must not widen the wire schema."""
    assert "template" not in NORMALISED_FIELD_NAMES
    assert "template_id" in NORMALISED_FIELD_NAMES


def test_a_rung_cannot_hold_more_events_than_its_size() -> None:
    with pytest.raises(InvalidConfigurationError, match="exceed"):
        CorpusSlice(
            corpus_id="fixture",
            rung_size=1000,
            subsample_seed=1,
            manifest_hash="abc",
            event_count=1001,
        )


def test_evidence_ranks_must_be_contiguous_and_ordered() -> None:
    out_of_order = (
        RetrievedEvidence(event_id="a", rendered_text="", score=0.9, rank=2),
        RetrievedEvidence(event_id="b", rendered_text="", score=0.8, rank=1),
    )
    with pytest.raises(InvalidConfigurationError, match="1..n"):
        RetrievalResult(
            query_id="PL-0001",
            arm_id="a1_bm25",
            evidence=out_of_order,
            retrieval_latency_ms=1.0,
            config_hash="abc",
        )


def test_truncating_a_result_keeps_the_ranks_valid() -> None:
    evidence = tuple(
        RetrievedEvidence(event_id=f"e{rank}", rendered_text="", score=1.0 / rank, rank=rank)
        for rank in range(1, 6)
    )
    result = RetrievalResult(
        query_id="PL-0001",
        arm_id="a1_bm25",
        evidence=evidence,
        retrieval_latency_ms=1.0,
        config_hash="abc",
    )
    assert result.truncated_to(3).ranked_event_ids == ("e1", "e2", "e3")


@pytest.mark.parametrize(
    ("query_id", "handed_over"),
    [
        pytest.param("PL-0002", ("e1",), id="another query"),
        pytest.param("PL-0001", (), id="another hand-over"),
    ],
)
def test_an_agent_loops_log_must_name_the_query_and_the_evidence_it_explains(
    query_id: str, handed_over: tuple[str, ...]
) -> None:
    """A run writes the log beside the verdict; one describing another hand-over is a log of a
    loop that chose something else."""
    log = AgentLoopLog(
        query_id=query_id,
        question="Which host?",
        calls=(),
        stopped_because=LoopStop.CALL_BUDGET_SPENT,
        handed_over_event_ids=handed_over,
        refused_event_ids=(),
    )

    with pytest.raises(InvalidConfigurationError, match="agent loop's log"):
        RetrievalResult(
            query_id="PL-0001",
            arm_id="a6_agent_bm25",
            evidence=(RetrievedEvidence(event_id="e1", rendered_text="", score=1.0, rank=1),),
            retrieval_latency_ms=1.0,
            config_hash="abc",
            agent_loop_log=log,
        )


def test_metrics_must_match_the_class_they_describe() -> None:
    with pytest.raises(InvalidConfigurationError, match="CHAIN"):
        RetrievalMetrics(
            query_class=QueryClass.CHAIN,
            recall_at_k={10: 0.5},
            per_class=PointLookupRetrievalMetrics(hit_at_k={1: 1.0}, mrr=1.0),
            null_score_margin=0.0,
            p50_latency_ms=1.0,
            p95_latency_ms=2.0,
            index_build_seconds=0.1,
            index_size_bytes=1024,
        )


def test_chain_metrics_fit_the_chain_class() -> None:
    metrics = RetrievalMetrics(
        query_class=QueryClass.CHAIN,
        recall_at_k={10: 0.5},
        per_class=ChainRetrievalMetrics(
            step_recall_at_k={10: 0.75}, all_steps_found_at_k={10: 0.0}
        ),
        null_score_margin=0.0,
        p50_latency_ms=1.0,
        p95_latency_ms=2.0,
        index_build_seconds=0.1,
        index_size_bytes=1024,
    )
    assert metrics.query_class is QueryClass.CHAIN


def _verdict_metrics(query_class: QueryClass, chain: ChainVerdictMetrics | None) -> VerdictMetrics:
    return VerdictMetrics(
        query_class=query_class,
        false_negative_rate=0.1,
        missed_as_benign_rate=0.05,
        false_positive_rate=0.0,
        correct_abstention_rate=1.0,
        wrongful_abstention_rate=0.0,
        unreadable_reply_rate=0.0,
        answer_set_f1=0.8,
        citation_validity=1.0,
        citation_precision=0.9,
        citation_recall=0.7,
        gated_correctness=0.7,
        input_tokens_per_case=1200.0,
        output_tokens_per_case=180.0,
        cost_per_case=0.0,
        gpu_seconds_per_case=0.9,
        p50_latency_ms=900.0,
        p95_latency_ms=1800.0,
        chain=chain,
    )


def test_chain_verdicts_need_step_recall_and_order() -> None:
    with pytest.raises(InvalidConfigurationError, match="CHAIN"):
        _verdict_metrics(QueryClass.CHAIN, None)


def test_other_classes_have_no_chain_metrics_to_report() -> None:
    with pytest.raises(InvalidConfigurationError, match="POINT_LOOKUP"):
        _verdict_metrics(QueryClass.POINT_LOOKUP, ChainVerdictMetrics(0.5, 0.5))


def test_confidence_outside_the_unit_interval_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="confidence"):
        Verdict(
            classification=VerdictClassification.MALICIOUS,
            confidence=1.4,
            cited_event_ids=("auth.log#19",),
            answer_set=(),
            rationale="",
            has_abstained=False,
        )
