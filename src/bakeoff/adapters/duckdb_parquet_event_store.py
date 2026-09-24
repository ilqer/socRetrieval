"""One immutable Parquet file per corpus slice, read back through DuckDB."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import duckdb
import pyarrow as pa

from bakeoff.adapters.event_row import (
    EVENT_COLUMNS,
    EventRow,
    to_event_row,
    to_normalized_event,
)
from bakeoff.domain.errors import (
    CorpusNotAvailableError,
    InvalidConfigurationError,
    SliceAlreadyWrittenError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent

__all__ = ["EVENT_COLUMNS", "DuckDbParquetEventStore"]


class DuckDbParquetEventStore:
    def __init__(self, store_root: Path) -> None:
        if not store_root.is_dir():
            raise CorpusNotAvailableError(f"the event store root {store_root} does not exist")
        self._root = store_root

    def write(self, corpus_slice: CorpusSlice, events: Iterable[NormalizedEvent]) -> None:
        destination = self._path_of(corpus_slice)
        if destination.exists():
            raise SliceAlreadyWrittenError(str(destination))
        # Drained before a byte is written, so a source that fails midway leaves nothing behind.
        rows = [to_event_row(event) for event in events]
        if len(rows) != corpus_slice.event_count:
            raise InvalidConfigurationError(
                f"{corpus_slice.slice_id} claims {corpus_slice.event_count} events, got {len(rows)}"
            )
        # Written beside the destination and renamed, so a reader never sees half a slice. The
        # rename is atomic only within one filesystem, which is why the partial file lives here.
        partial_file = destination.with_name(f".{destination.name}.partial")
        try:
            _write_parquet(rows, partial_file)
            _flush_to_disk(partial_file)
            partial_file.replace(destination)
        finally:
            partial_file.unlink(missing_ok=True)

    def read(self, corpus_slice: CorpusSlice) -> Iterator[NormalizedEvent]:
        source = self._require(corpus_slice)
        columns = ", ".join(EVENT_COLUMNS)
        connection = duckdb.connect(":memory:")
        try:
            rows_read = connection.execute(
                f"SELECT {columns} FROM read_parquet(?) ORDER BY timestamp_utc, event_id",
                [str(source)],
            ).fetchall()
        finally:
            connection.close()
        return (to_normalized_event(EventRow(*row)) for row in rows_read)

    def event_count(self, corpus_slice: CorpusSlice) -> int:
        source = self._require(corpus_slice)
        connection = duckdb.connect(":memory:")
        try:
            counted = connection.execute("SELECT count(*) FROM read_parquet(?)", [str(source)])
            row = counted.fetchone()
        finally:
            connection.close()
        return int(row[0]) if row else 0

    def _path_of(self, corpus_slice: CorpusSlice) -> Path:
        name = (
            f"{corpus_slice.corpus_id}.r{corpus_slice.rung_size}"
            f".s{corpus_slice.subsample_seed}.{corpus_slice.manifest_hash}.parquet"
        )
        return self._root / name

    def _require(self, corpus_slice: CorpusSlice) -> Path:
        path = self._path_of(corpus_slice)
        if not path.is_file():
            raise CorpusNotAvailableError(f"{corpus_slice.slice_id} was never written")
        return path


def _write_parquet(rows: list[EventRow], destination: Path) -> None:
    """Hands DuckDB one columnar table; inserting row by row took minutes at 100k events."""
    columns = {column: [getattr(row, column) for row in rows] for column in EVENT_COLUMNS}
    schema = pa.schema([pa.field(column, _column_type(column)) for column in EVENT_COLUMNS])
    table = pa.table(columns, schema=schema)
    connection = duckdb.connect(":memory:")
    try:
        connection.register("events", table)
        connection.execute("COPY events TO ? (FORMAT PARQUET)", [str(destination)])
    finally:
        connection.close()


def _column_type(column: str) -> pa.DataType:
    """Everything is text except the instant and the masked-out template parameters."""
    if column == "timestamp_utc":
        return pa.timestamp("us")
    if column == "template_parameters":
        return pa.list_(pa.string())
    return pa.string()


def _flush_to_disk(path: Path) -> None:
    with path.open("r+b") as handle:  # Windows flushes only a handle open for writing
        os.fsync(handle.fileno())
