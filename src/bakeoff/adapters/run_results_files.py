"""A committed run read back: its manifest, each cell's means and what each query scored
(`parquet_result_sink`).

A run reported before per-query tables were written has means and nothing to test them with, so
it is refused by name rather than read as a cell with no evidence; report it again with
`run sweep --report --selection`. A run without its manifest is refused too: nothing would say
what it held constant, so nothing could say which other runs it may share a cell with.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from bakeoff.adapters.parquet_result_sink import (
    MANIFEST_NAME,
    PER_QUERY_DIRECTORY,
    RETRIEVAL_DIRECTORY,
)
from bakeoff.domain.decision_tables import RecordedArm, RecordedCell
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_manifest import RunManifest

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
    manifest = _read_manifest(run_directory / MANIFEST_NAME)
    return tuple(
        _recorded_cell(means_path, run_directory / PER_QUERY_DIRECTORY / means_path.name, manifest)
        for means_path in sorted(retrieval.glob("*.parquet"))
    )


def _read_manifest(path: Path) -> RunManifest:
    """The manifest `parquet_result_sink` wrote, read back into the domain type it came from."""
    if not path.is_file():
        raise InvalidConfigurationError(
            f"{path.parent} holds no {MANIFEST_NAME}, so nothing says what its arms were measured "
            "under and it cannot be pooled with any other run"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as unreadable:
        raise InvalidConfigurationError(f"{path} is not JSON: {unreadable}") from unreadable
    if not isinstance(payload, dict):
        raise InvalidConfigurationError(f"{path} holds {type(payload).__name__}, not a manifest")
    swept = payload.get("swept_configuration_count_by_arm_id")
    if not isinstance(swept, dict) or not all(
        isinstance(count, int) and not isinstance(count, bool) for count in swept.values()
    ):
        raise InvalidConfigurationError(
            f"{path}: swept_configuration_count_by_arm_id is {swept!r}, not a count per arm"
        )
    try:
        started_at_utc = datetime.fromisoformat(_text(payload, "started_at_utc", path))
    except ValueError as unreadable:
        raise InvalidConfigurationError(f"{path}: started_at_utc {unreadable}") from unreadable
    return RunManifest(
        run_id=_text(payload, "run_id", path),
        config_hash=_text(payload, "config_hash", path),
        protocol_version=_text(payload, "protocol_version", path),
        corpus_manifest_hash=_text(payload, "corpus_manifest_hash", path),
        code_revision=_text(payload, "code_revision", path),
        lockfile_hash=_text(payload, "lockfile_hash", path),
        hardware_profile=_text(payload, "hardware_profile", path),
        started_at_utc=started_at_utc,
        swept_configuration_count_by_arm_id={str(arm_id): count for arm_id, count in swept.items()},
    )


def _text(payload: Mapping[str, object], name: str, path: Path) -> str:
    value = payload.get(name)
    if not isinstance(value, str):
        raise InvalidConfigurationError(f"{path}: {name} is {value!r}, not text")
    return value


def _recorded_cell(means_path: Path, per_query_path: Path, manifest: RunManifest) -> RecordedCell:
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
        manifest=manifest,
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
