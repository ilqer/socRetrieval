"""One contract, two implementations, and the all-or-nothing rule that makes a table defensible."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import duckdb
import pytest

from bakeoff.adapters.in_memory_result_sink import InMemoryResultSink
from bakeoff.adapters.parquet_result_sink import (
    AGENT_TRANSCRIPT_DIRECTORY,
    MANIFEST_NAME,
    PER_QUERY_DIRECTORY,
    RETRIEVAL_DIRECTORY,
    VERDICT_DIRECTORY,
    VERDICT_PER_CASE_DIRECTORY,
    ParquetResultSink,
)
from bakeoff.domain.agents import AgentLoopLog, LoggedCall, LoopStop, ModelCost, ToolCall
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.metrics import (
    CaseOutcome,
    ChainVerdictMetrics,
    PointLookupRetrievalMetrics,
    QueryOutcome,
    RetrievalMetrics,
    VerdictMetrics,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.result_rows import (
    results_table_name,
    retrieval_result_row,
    verdict_result_row,
)
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.run_manifest import RunManifest

MANIFEST = RunManifest(
    run_id="run-0001",
    config_hash="abc123",
    protocol_version="1.0.0",
    corpus_manifest_hash="def456",
    code_revision="0.1.0",
    lockfile_hash="789abc",
    hardware_profile="test",
    started_at_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
    swept_configuration_count_by_arm_id={"a1_bm25": 5120, "a2_dense": 12},
)


def run_configuration(arm_id: str = "a1_bm25", rung_size: int = 1000) -> RunConfiguration:
    return RunConfiguration(
        corpus_id="fixture",
        rung_size=rung_size,
        query_class=QueryClass.POINT_LOOKUP,
        arm_id=arm_id,
        arm_options=MappingProxyType({}),
        generator_model_version="none",
        prompt_template_id="none",
        evidence_block_format="none",
        generator_temperature=0.0,
        generator_max_output_tokens=4000,
        corpus_record_id="r1",
        corpus_manifest_hash="def456",
        rung_manifest_hash="ghi789",
        subsample_seed=20260918,
        normalisation_revision="0.1.0",
        template_miner_config_hash="jkl012",
        evidence_ordering_rule="chronological_by_timestamp",
        per_event_token_cap=512,
        hardware_profile="test",
        lockfile_hash="789abc",
    )


def metrics_of(mrr: float = 0.75) -> RetrievalMetrics:
    return RetrievalMetrics(
        query_class=QueryClass.POINT_LOOKUP,
        recall_at_k={1: 0.5, 5: 1.0},
        per_class=PointLookupRetrievalMetrics(hit_at_k={1: 0.5, 5: 1.0}, mrr=mrr),
        null_score_margin=6.0,
        p50_latency_ms=2.0,
        p95_latency_ms=4.0,
        index_build_seconds=0.25,
        index_size_bytes=4096,
    )


def test_a_row_carries_the_cell_that_produced_it_then_the_numbers() -> None:
    row = retrieval_result_row(run_configuration(), metrics_of())

    assert row["corpus_id"] == "fixture"
    assert row["query_class"] == "POINT_LOOKUP"
    assert row["rung_size"] == 1000
    assert row["arm_id"] == "a1_bm25"
    assert row["config_hash"] == run_configuration().config_hash
    assert row["recall_at_1"] == pytest.approx(0.5)
    assert row["hit_at_5"] == pytest.approx(1.0)
    assert row["mrr"] == pytest.approx(0.75)


def test_a_mapping_of_depths_becomes_one_column_each() -> None:
    """A results table with a nested column is a table nothing can group by."""
    row = retrieval_result_row(run_configuration(), metrics_of())

    assert {"recall_at_1", "recall_at_5", "hit_at_1", "hit_at_5"} <= set(row)
    assert "recall_at_k" not in row


def test_one_table_per_corpus_class_and_rung() -> None:
    assert results_table_name(run_configuration(rung_size=1000)) == "fixture__POINT_LOOKUP__1000"
    assert results_table_name(run_configuration(rung_size=10000)) == "fixture__POINT_LOOKUP__10000"


def test_what_was_recorded_and_never_committed_was_never_written() -> None:
    sink = InMemoryResultSink()

    sink.record_retrieval(run_configuration(), metrics_of())

    assert sink.table_names == ()


def test_committing_publishes_every_arm_of_the_cell() -> None:
    sink = InMemoryResultSink()
    sink.record_retrieval(run_configuration("a1_bm25"), metrics_of(0.75))
    sink.record_retrieval(run_configuration("a2_dense"), metrics_of(0.50))

    sink.commit()

    rows = sink.rows_of("fixture__POINT_LOOKUP__1000")
    assert [row["arm_id"] for row in rows] == ["a1_bm25", "a2_dense"]


def test_the_parquet_run_holds_its_manifest_and_one_file_per_cell(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(rung_size=1000), metrics_of())
    sink.record_retrieval(run_configuration(rung_size=10000), metrics_of())

    sink.commit()

    run = tmp_path / "run-0001"
    manifest = json.loads((run / MANIFEST_NAME).read_text())
    assert manifest["config_hash"] == "abc123"
    assert manifest["started_at_utc"] == "2026-03-01T09:00:00+00:00"
    # An arm that tried 5,120 configurations had more chances to look good than one that tried
    # twelve. The asymmetry is legitimate; burying it in a build phase is not.
    assert manifest["swept_configuration_count_by_arm_id"] == {"a1_bm25": 5120, "a2_dense": 12}
    assert sorted(path.name for path in (run / RETRIEVAL_DIRECTORY).iterdir()) == [
        "fixture__POINT_LOOKUP__1000.parquet",
        "fixture__POINT_LOOKUP__10000.parquet",
    ]


def test_the_written_table_reads_back_as_columns(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())
    sink.commit()

    written = tmp_path / "run-0001" / RETRIEVAL_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet"
    rows = duckdb.connect().execute(f"SELECT mrr, arm_id FROM '{written}'").fetchall()

    assert rows == [(0.75, "a1_bm25")]


def test_nothing_reaches_the_disk_before_the_commit(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)

    sink.record_retrieval(run_configuration(), metrics_of())

    assert list(tmp_path.iterdir()) == []


def test_a_commit_that_fails_midway_leaves_no_readable_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run directory a reader would happily load, holding a third of the comparison, is worse
    than no run directory at all."""
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())

    def fail(*_arguments: object, **_keywords: object) -> None:
        raise OSError("the disk filled up")

    monkeypatch.setattr("bakeoff.adapters.parquet_result_sink._write_parquet", fail)
    with pytest.raises(OSError, match="disk filled up"):
        sink.commit()

    assert list(tmp_path.iterdir()) == []


def test_a_committed_run_is_never_overwritten(tmp_path: Path) -> None:
    def write() -> None:
        sink = ParquetResultSink(tmp_path, MANIFEST)
        sink.record_retrieval(run_configuration(), metrics_of())
        sink.commit()

    write()

    with pytest.raises(SliceAlreadyWrittenError, match="never overwritten"):
        write()


def test_a_run_without_a_zone_on_its_start_time_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="timezone"):
        RunManifest(
            run_id="run-0002",
            config_hash="abc",
            protocol_version="1.0.0",
            corpus_manifest_hash="def",
            code_revision="0.1.0",
            lockfile_hash="789",
            hardware_profile="test",
            started_at_utc=datetime(2026, 3, 1, 9, 0),  # noqa: DTZ001
            swept_configuration_count_by_arm_id={"a1_bm25": 1},
        )


def test_an_arm_that_swept_nothing_could_not_have_reported_a_configuration() -> None:
    with pytest.raises(InvalidConfigurationError, match="a1_bm25"):
        RunManifest(
            run_id="run-0003",
            config_hash="abc",
            protocol_version="1.0.0",
            corpus_manifest_hash="def",
            code_revision="0.1.0",
            lockfile_hash="789",
            hardware_profile="test",
            started_at_utc=datetime(2026, 3, 1, 9, 0, tzinfo=UTC),
            swept_configuration_count_by_arm_id={"a1_bm25": 0},
        )


def verdict_metrics_of(gated_correctness: float = 0.5) -> VerdictMetrics:
    return VerdictMetrics(
        query_class=QueryClass.POINT_LOOKUP,
        false_negative_rate=0.25,
        missed_as_benign_rate=0.125,
        false_positive_rate=0.1,
        correct_abstention_rate=0.9,
        wrongful_abstention_rate=0.05,
        unreadable_reply_rate=0.02,
        answer_set_f1=0.6,
        citation_validity=0.95,
        citation_precision=0.7,
        citation_recall=0.8,
        gated_correctness=gated_correctness,
        input_tokens_per_case=1800.0,
        output_tokens_per_case=220.0,
        cost_per_case=0.0,
        gpu_seconds_per_case=1.5,
        p50_latency_ms=1400.0,
        p95_latency_ms=2600.0,
    )


def test_a_verdict_row_carries_the_cell_that_produced_it_then_the_numbers() -> None:
    row = verdict_result_row(run_configuration(), verdict_metrics_of())

    assert row["corpus_id"] == "fixture"
    assert row["query_class"] == "POINT_LOOKUP"
    assert row["arm_id"] == "a1_bm25"
    assert row["false_negative_rate"] == pytest.approx(0.25)
    assert row["missed_as_benign_rate"] == pytest.approx(0.125)
    assert row["unreadable_reply_rate"] == pytest.approx(0.02)
    assert row["gated_correctness"] == pytest.approx(0.5)
    assert row["gpu_seconds_per_case"] == pytest.approx(1.5)
    assert row["cost_per_case"] == pytest.approx(0.0)
    assert row["p95_latency_ms"] == pytest.approx(2600.0)


def test_a_verdict_row_names_the_generator_that_produced_it() -> None:
    """Mode R is the same whoever generates; mode E is a measurement of one model."""
    row = verdict_result_row(run_configuration(), verdict_metrics_of())

    assert row["generator_model_version"] == "none"
    assert row["prompt_template_id"] == "none"


def test_only_a_chain_row_carries_the_chain_columns() -> None:
    row = verdict_result_row(run_configuration(), verdict_metrics_of())

    assert "step_recall" not in row
    assert "order_agreement_tau" not in row


def test_a_chain_verdict_row_carries_step_recall_and_order_agreement() -> None:
    metrics = VerdictMetrics(
        **{
            **{
                name: getattr(verdict_metrics_of(), name)
                for name in (
                    "false_negative_rate",
                    "missed_as_benign_rate",
                    "false_positive_rate",
                    "correct_abstention_rate",
                    "wrongful_abstention_rate",
                    "unreadable_reply_rate",
                    "answer_set_f1",
                    "citation_validity",
                    "citation_precision",
                    "citation_recall",
                    "gated_correctness",
                    "input_tokens_per_case",
                    "output_tokens_per_case",
                    "cost_per_case",
                    "gpu_seconds_per_case",
                    "p50_latency_ms",
                    "p95_latency_ms",
                )
            },
            "query_class": QueryClass.CHAIN,
            "chain": ChainVerdictMetrics(step_recall=0.4, order_agreement_tau=0.75),
        }
    )

    row = verdict_result_row(run_configuration(), metrics)

    assert row["step_recall"] == pytest.approx(0.4)
    assert row["order_agreement_tau"] == pytest.approx(0.75)


def test_the_in_memory_sink_holds_verdicts_under_the_same_commit_rule() -> None:
    sink = InMemoryResultSink()
    sink.record_verdict(run_configuration(), verdict_metrics_of())

    assert sink.table_names == ()

    sink.commit()

    rows = sink.verdict_rows_of(results_table_name(run_configuration()))
    assert [row["gated_correctness"] for row in rows] == [pytest.approx(0.5)]
    assert sink.rows_of(results_table_name(run_configuration())) == ()


def test_retrieval_and_verdict_tables_of_one_cell_stay_apart(tmp_path: Path) -> None:
    """One cell produces two tables of different shapes; pooling them would mean a row whose
    half the columns are null, which is the stringly typed record the types exist to prevent."""
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())
    sink.record_verdict(run_configuration(), verdict_metrics_of())

    sink.commit()

    run = tmp_path / "run-0001"
    assert [path.name for path in (run / RETRIEVAL_DIRECTORY).iterdir()] == [
        "fixture__POINT_LOOKUP__1000.parquet"
    ]
    assert [path.name for path in (run / VERDICT_DIRECTORY).iterdir()] == [
        "fixture__POINT_LOOKUP__1000.parquet"
    ]


def test_a_run_with_no_verdicts_writes_no_verdict_directory(tmp_path: Path) -> None:
    """Mode R runs on its own constantly; an empty directory would read as a mode-E run of zero
    cases rather than a sweep that never generated."""
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())

    sink.commit()

    assert not (tmp_path / "run-0001" / VERDICT_DIRECTORY).exists()


def test_the_written_verdict_table_reads_back_as_columns(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_verdict(run_configuration(), verdict_metrics_of())

    sink.commit()

    written = tmp_path / "run-0001" / VERDICT_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet"
    rows = (
        duckdb.connect()
        .execute(f"SELECT missed_as_benign_rate, generator_model_version FROM '{written}'")
        .fetchall()
    )

    assert rows == [(0.125, "none")]


OUTCOMES = (
    QueryOutcome("q1", {"mrr": 0.5, "hit_at_1": 0.0}),
    QueryOutcome("q2", {"mrr": 1.0, "hit_at_1": 1.0}),
)


def test_what_each_query_scored_is_written_beside_the_means_on_commit(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())
    sink.record_query_outcomes(run_configuration(), OUTCOMES)
    assert not (tmp_path / "run-0001").exists()

    sink.commit()

    written = tmp_path / "run-0001" / PER_QUERY_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet"
    rows = (
        duckdb.connect()
        .execute(f"SELECT arm_id, query_id, mrr, hit_at_1 FROM '{written}' ORDER BY query_id")
        .fetchall()
    )
    assert rows == [("a1_bm25", "q1", 0.5, 0.0), ("a1_bm25", "q2", 1.0, 1.0)]


def test_the_in_memory_sink_holds_query_outcomes_until_the_commit() -> None:
    sink = InMemoryResultSink()
    sink.record_query_outcomes(run_configuration(), OUTCOMES)
    assert sink.query_outcome_rows_of("fixture__POINT_LOOKUP__1000") == ()

    sink.commit()

    assert [
        row["query_id"] for row in sink.query_outcome_rows_of("fixture__POINT_LOOKUP__1000")
    ] == [
        "q1",
        "q2",
    ]


def case_outcome_of(query_id: str, *, is_attack: bool) -> CaseOutcome:
    """An attack answered benign, or a null case that abstained: each leaves the other's columns
    null, which is what the table has to carry through."""
    return CaseOutcome(
        query_id=query_id,
        is_false_negative=True if is_attack else None,
        is_missed_as_benign=True if is_attack else None,
        is_false_positive=None if is_attack else False,
        has_abstained=not is_attack,
        is_correct_abstention=None if is_attack else True,
        is_wrongful_abstention=False if is_attack else None,
        is_unreadable_reply=False,
        answer_set_f1=0.0 if is_attack else None,
        citation_validity=None,
        citation_precision=None,
        citation_recall=0.0 if is_attack else None,
        is_gated_correct=not is_attack,
        input_token_count=1800,
        output_token_count=220,
        gpu_seconds=1.5,
        step_recall=None,
        order_agreement_tau=None,
    )


CASE_OUTCOMES = (case_outcome_of("q1", is_attack=True), case_outcome_of("n1", is_attack=False))


def test_what_each_case_scored_is_written_beside_the_verdict_means_on_commit(
    tmp_path: Path,
) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_verdict(run_configuration(), verdict_metrics_of())
    sink.record_case_outcomes(run_configuration(), CASE_OUTCOMES)
    assert not (tmp_path / "run-0001").exists()

    sink.commit()

    run = tmp_path / "run-0001"
    written = run / VERDICT_PER_CASE_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet"
    rows = (
        duckdb.connect()
        .execute(
            "SELECT arm_id, config_hash, query_id, is_false_negative, is_correct_abstention, "
            f"is_unreadable_reply, input_token_count FROM '{written}' ORDER BY query_id"
        )
        .fetchall()
    )
    config_hash = run_configuration().config_hash
    assert rows == [
        ("a1_bm25", config_hash, "n1", None, True, False, 1800),
        ("a1_bm25", config_hash, "q1", True, None, False, 1800),
    ]
    assert (run / VERDICT_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet").is_file()


def test_a_run_with_no_verdicts_writes_no_per_case_directory(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_retrieval(run_configuration(), metrics_of())

    sink.commit()

    assert not (tmp_path / "run-0001" / VERDICT_PER_CASE_DIRECTORY).exists()


def test_the_in_memory_sink_holds_case_outcomes_until_the_commit() -> None:
    sink = InMemoryResultSink()
    sink.record_case_outcomes(run_configuration(), CASE_OUTCOMES)
    assert sink.case_outcome_rows_of("fixture__POINT_LOOKUP__1000") == ()

    sink.commit()

    rows = sink.case_outcome_rows_of("fixture__POINT_LOOKUP__1000")
    assert [(row["query_id"], row["is_false_negative"]) for row in rows] == [
        ("q1", True),
        ("n1", None),
    ]
    assert sink.query_outcome_rows_of("fixture__POINT_LOOKUP__1000") == ()


A5_RUN = run_configuration("a5_text_to_query")
A5_TRANSCRIPT = "fixture__POINT_LOOKUP__1000__a5_text_to_query.jsonl"


def agent_loop_log_of(query_id: str) -> AgentLoopLog:
    """A statement that failed, then a finish that handed over e1."""
    return AgentLoopLog(
        query_id=query_id,
        question=f"question {query_id}",
        calls=(
            LoggedCall(
                ToolCall("run_sql", {"sql": "SELECT event_id FROM nowhere"}),
                "The query failed: Catalog Error: Table with name nowhere does not exist!",
                ModelCost(input_token_count=1800, output_token_count=40, gpu_seconds=1.5),
            ),
            LoggedCall(
                ToolCall("finish", {"sql": "SELECT event_id FROM events LIMIT 1"}),
                "Row count: 1. The first 1:\nevent_id=e1",
                ModelCost(input_token_count=1900, output_token_count=30, gpu_seconds=1.25),
            ),
        ),
        stopped_because=LoopStop.FINISHED,
        handed_over_event_ids=("e1",),
        refused_event_ids=(),
    )


def test_each_agent_loop_is_written_as_one_json_line_beside_the_verdicts_on_commit(
    tmp_path: Path,
) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_verdict(A5_RUN, verdict_metrics_of())
    sink.record_agent_loop_logs(A5_RUN, [agent_loop_log_of("q1"), agent_loop_log_of("n1")])
    assert not (tmp_path / "run-0001").exists()

    sink.commit()

    run = tmp_path / "run-0001"
    written = run / AGENT_TRANSCRIPT_DIRECTORY / A5_TRANSCRIPT
    lines = [json.loads(line) for line in written.read_text(encoding="utf-8").splitlines()]
    assert [line["query_id"] for line in lines] == ["q1", "n1"]
    assert lines[0]["stopped_because"] == "finished"
    assert lines[0]["handed_over_event_ids"] == ["e1"]
    assert lines[0]["calls"][0] == {
        "tool": "run_sql",
        "arguments": {"sql": "SELECT event_id FROM nowhere"},
        "output": "The query failed: Catalog Error: Table with name nowhere does not exist!",
        "cost": {"input_token_count": 1800, "output_token_count": 40, "gpu_seconds": 1.5},
    }
    assert lines[0]["model_cost"] == {
        "input_token_count": 3700,
        "output_token_count": 70,
        "gpu_seconds": 2.75,
    }
    assert (run / VERDICT_DIRECTORY / "fixture__POINT_LOOKUP__1000.parquet").is_file()


def test_a_run_with_no_agent_loop_writes_no_transcript_directory(tmp_path: Path) -> None:
    sink = ParquetResultSink(tmp_path, MANIFEST)
    sink.record_verdict(run_configuration(), verdict_metrics_of())

    sink.commit()

    assert not (tmp_path / "run-0001" / AGENT_TRANSCRIPT_DIRECTORY).exists()


def test_the_in_memory_sink_holds_agent_loop_logs_until_the_commit() -> None:
    sink = InMemoryResultSink()
    sink.record_agent_loop_logs(A5_RUN, [agent_loop_log_of("q1")])
    assert sink.agent_loop_logs_of(A5_RUN.arm_cell_id) == ()

    sink.commit()

    assert sink.agent_loop_logs_of(A5_RUN.arm_cell_id) == (agent_loop_log_of("q1"),)
