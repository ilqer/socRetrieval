"""A committed run read back: each cell's means and what each query scored (`parquet_result_sink`).

A run reported before per-query tables were written has means and nothing to test them with, so
it is refused by name rather than read as a cell with no evidence; report it again with
`run sweep --report --selection`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pyarrow.parquet as pq

from bakeoff.adapters.parquet_result_sink import PER_QUERY_DIRECTORY, RETRIEVAL_DIRECTORY
from bakeoff.domain.decision_tables import RecordedArm, RecordedCell
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass

_CELL_COLUMNS = frozenset({"corpus_id", "query_class", "rung_size", "arm_id", "config_hash"})
_COST_COLUMNS = frozenset(
    {
        "null_score_margin",
        "p50_latency_ms",
        "p95_latency_ms",
        "index_build_seconds",
        "index_size_bytes",
    }
)
"""Columns of the means table that are not a mean over queries, so have no per-query value."""


def read_recorded_cells(run_directory: Path) -> tuple[RecordedCell, ...]:
    retrieval = run_directory / RETRIEVAL_DIRECTORY
    if not retrieval.is_dir():
        raise InvalidConfigurationError(f"{run_directory} holds no retrieval tables")
    return tuple(
        _recorded_cell(means_path, run_directory / PER_QUERY_DIRECTORY / means_path.name)
        for means_path in sorted(retrieval.glob("*.parquet"))
    )


def _recorded_cell(means_path: Path, per_query_path: Path) -> RecordedCell:
    if not per_query_path.is_file():
        raise InvalidConfigurationError(
            f"{means_path} has no per-query table beside it, so no difference in it can be "
            "tested; report the run again with `run sweep --report --selection`"
        )
    mean_rows = pq.read_table(means_path).to_pylist()
    query_rows = pq.read_table(per_query_path).to_pylist()
    first = mean_rows[0]
    return RecordedCell(
        corpus_id=str(first["corpus_id"]),
        query_class=QueryClass(str(first["query_class"])),
        rung_size=int(first["rung_size"]),
        arms=tuple(
            _recorded_arm(row, [query for query in query_rows if query["arm_id"] == row["arm_id"]])
            for row in mean_rows
        ),
    )


def _recorded_arm(
    mean_row: Mapping[str, object], query_rows: list[dict[str, object]]
) -> RecordedArm:
    metric_names = sorted(set(mean_row) - _CELL_COLUMNS - _COST_COLUMNS)
    return RecordedArm(
        arm_id=str(mean_row["arm_id"]),
        mean_by_metric_name={name: _number(mean_row[name]) for name in metric_names},
        p95_latency_ms=_number(mean_row["p95_latency_ms"]),
        index_build_seconds=_number(mean_row["index_build_seconds"]),
        value_by_query_id_by_metric_name={
            name: {str(row["query_id"]): _number(row[name]) for row in query_rows if name in row}
            for name in metric_names
        },
    )


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidConfigurationError(f"a results table holds {value!r} where a number belongs")
    return float(value)
