"""One row of the results table, flattened from the metrics of one cell.

The mappings a metric carries (`recall_at_k` and friends) become one column per depth, because a
results table with a nested column is a table nothing can group by. Which columns exist follows
from the query class, and a table holds exactly one class, so every row in a file has one shape.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.domain.metrics import (
    ChainRetrievalMetrics,
    PointLookupRetrievalMetrics,
    PrecedentRetrievalMetrics,
    RetrievalMetrics,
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
    row |= _at_depth("recall_at", metrics.recall_at_k)
    row |= _per_class_columns(metrics)
    return row


def results_table_name(run_configuration: RunConfiguration) -> str:
    """One table per cell (protocol `reporting`), named for the cell it holds.

    Derived from `cell_id` rather than spelling the coordinates a second time: two copies of what
    a cell is drift the day one of them gains a coordinate.
    """
    return run_configuration.cell_id.replace("/", "__")


def _per_class_columns(metrics: RetrievalMetrics) -> Mapping[str, ResultCell]:
    per_class = metrics.per_class
    if isinstance(per_class, PointLookupRetrievalMetrics):
        return _at_depth("hit_at", per_class.hit_at_k) | {"mrr": per_class.mrr}
    if isinstance(per_class, PrecedentRetrievalMetrics):
        return {
            "ndcg_at_10": per_class.ndcg_at_10,
            "incident_recall_at_10": per_class.incident_recall_at_10,
        }
    return _chain_columns(per_class)


def _chain_columns(per_class: ChainRetrievalMetrics) -> Mapping[str, ResultCell]:
    return _at_depth("step_recall_at", per_class.step_recall_at_k) | _at_depth(
        "all_steps_found_at", per_class.all_steps_found_at_k
    )


def _at_depth(prefix: str, by_depth: Mapping[int, float]) -> dict[str, ResultCell]:
    return {f"{prefix}_{depth}": value for depth, value in sorted(by_depth.items())}
