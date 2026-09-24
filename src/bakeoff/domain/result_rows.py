"""One row of the results table, flattened from the metrics of one cell.

The mappings a metric carries (`recall_at_k` and friends) become one column per depth, because a
results table with a nested column is a table nothing can group by. Which columns exist follows
from the query class, and a table holds exactly one class, so every row in a file has one shape.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.metrics import (
    ChainRetrievalMetrics,
    ChainVerdictMetrics,
    PointLookupRetrievalMetrics,
    PrecedentRetrievalMetrics,
    QueryOutcome,
    RetrievalMetrics,
    VerdictMetrics,
)
from bakeoff.domain.run_configuration import RunConfiguration

type ResultCell = str | int | float


def retrieval_result_row(
    run_configuration: RunConfiguration, metrics: RetrievalMetrics
) -> Mapping[str, ResultCell]:
    """The cell that produced the numbers, then the numbers. Never pooled across cells."""
    row: dict[str, ResultCell] = {
        "corpus_id": run_configuration.corpus_id,
        "query_class": run_configuration.query_class.value,
        "rung_size": run_configuration.rung_size,
        "arm_id": run_configuration.arm_id,
        "config_hash": run_configuration.config_hash,
        "null_score_margin": metrics.null_score_margin,
        "p50_latency_ms": metrics.p50_latency_ms,
        "p95_latency_ms": metrics.p95_latency_ms,
        "index_build_seconds": metrics.index_build_seconds,
        "index_size_bytes": metrics.index_size_bytes,
    }
    row |= retrieval_metric_columns(metrics)
    return row


def retrieval_metric_columns(metrics: RetrievalMetrics) -> Mapping[str, float]:
    """The columns that are a mean over the answerable queries, and so have a per-query value."""
    return {**_at_depth("recall_at", metrics.recall_at_k), **_per_class_columns(metrics)}


def query_outcome_rows(
    run_configuration: RunConfiguration, outcomes: Sequence[QueryOutcome]
) -> tuple[Mapping[str, ResultCell], ...]:
    """One row per query, in the cell's own table shape: the cell, the query, then its values."""
    cell: dict[str, ResultCell] = {
        "corpus_id": run_configuration.corpus_id,
        "query_class": run_configuration.query_class.value,
        "rung_size": run_configuration.rung_size,
        "arm_id": run_configuration.arm_id,
        "config_hash": run_configuration.config_hash,
    }
    return tuple(
        cell | {"query_id": outcome.query_id} | dict(sorted(outcome.value_by_metric_name.items()))
        for outcome in outcomes
    )


def verdict_result_row(
    run_configuration: RunConfiguration, metrics: VerdictMetrics
) -> Mapping[str, ResultCell]:
    """The mode-E row. Names the generator too, which the mode-R row has no reason to.

    A ranked list is the same list whoever reads it, so a retrieval row is a measurement of an
    arm. A verdict is a measurement of one arm and one model reading one prompt, and a table that
    does not say which model would let two runs of different models sit in one column.
    """
    row: dict[str, ResultCell] = {
        "corpus_id": run_configuration.corpus_id,
        "query_class": run_configuration.query_class.value,
        "rung_size": run_configuration.rung_size,
        "arm_id": run_configuration.arm_id,
        "config_hash": run_configuration.config_hash,
        "generator_model_version": run_configuration.generator_model_version,
        "prompt_template_id": run_configuration.prompt_template_id,
        "false_negative_rate": metrics.false_negative_rate,
        "missed_as_benign_rate": metrics.missed_as_benign_rate,
        "false_positive_rate": metrics.false_positive_rate,
        "correct_abstention_rate": metrics.correct_abstention_rate,
        "wrongful_abstention_rate": metrics.wrongful_abstention_rate,
        "answer_set_f1": metrics.answer_set_f1,
        "citation_validity": metrics.citation_validity,
        "citation_precision": metrics.citation_precision,
        "citation_recall": metrics.citation_recall,
        "gated_correctness": metrics.gated_correctness,
        "input_tokens_per_case": metrics.input_tokens_per_case,
        "output_tokens_per_case": metrics.output_tokens_per_case,
        "cost_per_case": metrics.cost_per_case,
        "gpu_seconds_per_case": metrics.gpu_seconds_per_case,
        "p50_latency_ms": metrics.p50_latency_ms,
        "p95_latency_ms": metrics.p95_latency_ms,
    }
    row |= _chain_verdict_columns(metrics.chain)
    return row


def _chain_verdict_columns(chain: ChainVerdictMetrics | None) -> dict[str, ResultCell]:
    """Absent rather than null on the other two classes: a table holds one class, so a column
    every row of it leaves empty is a column that class does not have."""
    if chain is None:
        return {}
    return {"step_recall": chain.step_recall, "order_agreement_tau": chain.order_agreement_tau}


def results_table_name(run_configuration: RunConfiguration) -> str:
    """One table per cell (protocol `reporting`), named for the cell it holds.

    Derived from `cell_id` rather than spelling the coordinates a second time: two copies of what
    a cell is drift the day one of them gains a coordinate.
    """
    return run_configuration.cell_id.replace("/", "__")


def _per_class_columns(metrics: RetrievalMetrics) -> Mapping[str, float]:
    per_class = metrics.per_class
    if isinstance(per_class, PointLookupRetrievalMetrics):
        return _at_depth("hit_at", per_class.hit_at_k) | {"mrr": per_class.mrr}
    if isinstance(per_class, PrecedentRetrievalMetrics):
        return {
            "ndcg_at_10": per_class.ndcg_at_10,
            "incident_recall_at_10": per_class.incident_recall_at_10,
        }
    return _chain_columns(per_class)


def _chain_columns(per_class: ChainRetrievalMetrics) -> Mapping[str, float]:
    return _at_depth("step_recall_at", per_class.step_recall_at_k) | _at_depth(
        "all_steps_found_at", per_class.all_steps_found_at_k
    )


def _at_depth(prefix: str, by_depth: Mapping[int, float]) -> dict[str, float]:
    return {f"{prefix}_{depth}": value for depth, value in sorted(by_depth.items())}
