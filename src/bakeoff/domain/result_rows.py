"""One row of the results table, flattened from the metrics of one cell.

The mappings a metric carries (`recall_at_k` and friends) become one column per depth, because a
results table with a nested column is a table nothing can group by. Which columns exist follows
from the query class, and a table holds exactly one class, so every row in a file has one shape.

A sweep's progress trail keeps each measurement as its retrieval row, so the flattening is also
read backwards (`retrieval_metrics_from_row`) when a sweep resumes from a trail.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.metrics import (
    CaseOutcome,
    ChainRetrievalMetrics,
    ChainVerdictMetrics,
    ClassRetrievalMetrics,
    PointLookupRetrievalMetrics,
    PrecedentRetrievalMetrics,
    QueryOutcome,
    RetrievalMetrics,
    VerdictMetrics,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import RunConfiguration

type ResultCell = str | int | float
type CaseOutcomeCell = ResultCell | None
"""A per-case value may be absent: a column that cannot be true of a case is null for it."""

PER_CASE_COLUMN_BY_VERDICT_COLUMN: Final[Mapping[str, str]] = {
    "false_negative_rate": "is_false_negative",
    "missed_as_benign_rate": "is_missed_as_benign",
    "false_positive_rate": "is_false_positive",
    "correct_abstention_rate": "is_correct_abstention",
    "wrongful_abstention_rate": "is_wrongful_abstention",
    "unreadable_reply_rate": "is_unreadable_reply",
    "answer_set_f1": "answer_set_f1",
    "citation_validity": "citation_validity",
    "citation_precision": "citation_precision",
    "citation_recall": "citation_recall",
    "gated_correctness": "is_gated_correct",
    "input_tokens_per_case": "input_token_count",
    "output_tokens_per_case": "output_token_count",
    "gpu_seconds_per_case": "gpu_seconds",
    "step_recall": "step_recall",
    "order_agreement_tau": "order_agreement_tau",
}
"""Which per-case column each verdict mean is the mean of, over the cases where it is not null.

A rate and one case's outcome are named apart (`false_negative_rate`, `is_false_negative`), unlike
mode R where a query's value carries its mean's name, so the pairing is written down once, here,
for whatever reads the two tables together; a test holds it to both row builders."""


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


def retrieval_metrics_from_row(row: Mapping[str, ResultCell]) -> RetrievalMetrics:
    """`retrieval_result_row` read backwards: the metrics a row was flattened from.

    Every depth column returns to the mapping it came from and every number keeps the value it was
    written with, so the row built again from these metrics is the row that was written. Columns
    that are not metrics, a trail's own among them, are left alone.
    """
    query_class = QueryClass(_text_column(row, "query_class"))
    return RetrievalMetrics(
        query_class=query_class,
        recall_at_k=_by_depth(row, "recall_at"),
        per_class=_per_class_metrics_of(row, query_class),
        null_score_margin=_number_column(row, "null_score_margin"),
        p50_latency_ms=_number_column(row, "p50_latency_ms"),
        p95_latency_ms=_number_column(row, "p95_latency_ms"),
        index_build_seconds=_number_column(row, "index_build_seconds"),
        index_size_bytes=_whole_number_column(row, "index_size_bytes"),
    )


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
    row: dict[str, ResultCell] = dict(_verdict_cell_columns(run_configuration))
    row |= verdict_metric_columns(metrics)
    row |= {
        "cost_per_case": metrics.cost_per_case,
        "p50_latency_ms": metrics.p50_latency_ms,
        "p95_latency_ms": metrics.p95_latency_ms,
    }
    return row


def verdict_metric_columns(metrics: VerdictMetrics) -> Mapping[str, float]:
    """The verdict columns that are a mean over cases, and so have a per-case value.

    Cost is left out because it is tokens times a price rather than something a case measured, and
    the latency percentiles because a percentile is not a mean.
    """
    columns = {
        "false_negative_rate": metrics.false_negative_rate,
        "missed_as_benign_rate": metrics.missed_as_benign_rate,
        "false_positive_rate": metrics.false_positive_rate,
        "correct_abstention_rate": metrics.correct_abstention_rate,
        "wrongful_abstention_rate": metrics.wrongful_abstention_rate,
        "unreadable_reply_rate": metrics.unreadable_reply_rate,
        "answer_set_f1": metrics.answer_set_f1,
        "citation_validity": metrics.citation_validity,
        "citation_precision": metrics.citation_precision,
        "citation_recall": metrics.citation_recall,
        "gated_correctness": metrics.gated_correctness,
        "input_tokens_per_case": metrics.input_tokens_per_case,
        "output_tokens_per_case": metrics.output_tokens_per_case,
        "gpu_seconds_per_case": metrics.gpu_seconds_per_case,
    }
    return columns | _chain_verdict_columns(metrics.chain)


def case_outcome_rows(
    run_configuration: RunConfiguration, outcomes: Sequence[CaseOutcome]
) -> tuple[Mapping[str, CaseOutcomeCell], ...]:
    """One row per mode-E case: the cell, the arm and the generator, the query, then its values.

    A column that cannot be true of a case is null in that case's row rather than left out, so
    every row of a table has one shape; the chain columns are absent outside CHAIN, as they are
    from the verdict row. `malicious_probability` is null wherever the server gave no log
    probabilities, and is the mean of no verdict column.
    """
    cell = _verdict_cell_columns(run_configuration)
    is_chain = run_configuration.query_class is QueryClass.CHAIN
    return tuple(cell | _case_columns(outcome, is_chain=is_chain) for outcome in outcomes)


def _case_columns(outcome: CaseOutcome, *, is_chain: bool) -> dict[str, CaseOutcomeCell]:
    columns: dict[str, CaseOutcomeCell] = {
        "query_id": outcome.query_id,
        "is_false_negative": outcome.is_false_negative,
        "is_missed_as_benign": outcome.is_missed_as_benign,
        "is_false_positive": outcome.is_false_positive,
        "has_abstained": outcome.has_abstained,
        "is_correct_abstention": outcome.is_correct_abstention,
        "is_wrongful_abstention": outcome.is_wrongful_abstention,
        "is_unreadable_reply": outcome.is_unreadable_reply,
        "answer_set_f1": outcome.answer_set_f1,
        "citation_validity": outcome.citation_validity,
        "citation_precision": outcome.citation_precision,
        "citation_recall": outcome.citation_recall,
        "is_gated_correct": outcome.is_gated_correct,
        "input_token_count": outcome.input_token_count,
        "output_token_count": outcome.output_token_count,
        "gpu_seconds": outcome.gpu_seconds,
        "malicious_probability": outcome.malicious_probability,
    }
    if is_chain:
        columns |= {
            "step_recall": outcome.step_recall,
            "order_agreement_tau": outcome.order_agreement_tau,
        }
    return columns


def _verdict_cell_columns(run_configuration: RunConfiguration) -> dict[str, ResultCell]:
    """What a verdict was measured on: the cell, the arm, the configuration and the generator."""
    return {
        "corpus_id": run_configuration.corpus_id,
        "query_class": run_configuration.query_class.value,
        "rung_size": run_configuration.rung_size,
        "arm_id": run_configuration.arm_id,
        "config_hash": run_configuration.config_hash,
        "generator_model_version": run_configuration.generator_model_version,
        "prompt_template_id": run_configuration.prompt_template_id,
    }


def _chain_verdict_columns(chain: ChainVerdictMetrics | None) -> dict[str, float]:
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


def _per_class_metrics_of(
    row: Mapping[str, ResultCell], query_class: QueryClass
) -> ClassRetrievalMetrics:
    if query_class is QueryClass.POINT_LOOKUP:
        return PointLookupRetrievalMetrics(
            hit_at_k=_by_depth(row, "hit_at"), mrr=_number_column(row, "mrr")
        )
    if query_class is QueryClass.PRECEDENT:
        return PrecedentRetrievalMetrics(
            ndcg_at_10=_number_column(row, "ndcg_at_10"),
            incident_recall_at_10=_number_column(row, "incident_recall_at_10"),
        )
    return ChainRetrievalMetrics(
        step_recall_at_k=_by_depth(row, "step_recall_at"),
        all_steps_found_at_k=_by_depth(row, "all_steps_found_at"),
    )


def _by_depth(row: Mapping[str, ResultCell], prefix: str) -> dict[int, float]:
    """`_at_depth` backwards: every `<prefix>_<depth>` column, keyed by its depth."""
    by_depth: dict[int, float] = {}
    for name in row:
        depth = name.removeprefix(f"{prefix}_")
        if name.startswith(f"{prefix}_") and depth.isdigit():
            by_depth[int(depth)] = _number_column(row, name)
    if not by_depth:
        raise InvalidConfigurationError(f"the row has no {prefix}_<depth> column")
    return by_depth


def _column(row: Mapping[str, ResultCell], name: str) -> ResultCell:
    try:
        return row[name]
    except KeyError as absent:
        raise InvalidConfigurationError(f"the row has no {name} column") from absent


def _text_column(row: Mapping[str, ResultCell], name: str) -> str:
    value = _column(row, name)
    if not isinstance(value, str):
        raise InvalidConfigurationError(f"{name} is {value!r}, not text")
    return value


def _number_column(row: Mapping[str, ResultCell], name: str) -> float:
    value = _column(row, name)
    if isinstance(value, str):
        raise InvalidConfigurationError(f"{name} is {value!r}, not a number")
    return float(value)


def _whole_number_column(row: Mapping[str, ResultCell], name: str) -> int:
    value = _column(row, name)
    if not isinstance(value, int):
        raise InvalidConfigurationError(f"{name} is {value!r}, not a whole number")
    return value
