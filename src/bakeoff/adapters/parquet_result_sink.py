"""The results table on disk: one Parquet file per cell, beside the manifest that explains it.

Nothing reaches the filesystem until `commit`. A sweep that crashed halfway through and left three
of nine cells behind would produce a table that reads cleanly and is missing two thirds of the
comparison, which is worse than no table at all (ARCHITECTURE.md section 10).

Each mode's means sit beside what each unit scored on its own, committed by the same rename:
`per_query/` beside `retrieval/`, and `verdict_per_case/` beside `verdict/`. A mean with no
per-unit values behind it is a number no paired test can check.

`agent_transcripts/` sits beside them too: every call each case's agent loop made, one JSON line
per case (`agent_transcript_lines`), which is how A5's `log_every_query` reaches the run. It is
not a table, so it is kept as lines a person can read, and committed with the verdicts it explains.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import duckdb
import pyarrow as pa

from bakeoff.adapters.agent_transcript_lines import (
    agent_transcript_file_name,
    agent_transcript_line,
)
from bakeoff.domain.agents import AgentLoopLog
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.metrics import CaseOutcome, QueryOutcome, RetrievalMetrics, VerdictMetrics
from bakeoff.domain.result_rows import (
    CaseOutcomeCell,
    ResultCell,
    case_outcome_rows,
    query_outcome_rows,
    results_table_name,
    retrieval_result_row,
    verdict_result_row,
)
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.run_manifest import RunManifest

MANIFEST_NAME = "manifest.json"
RETRIEVAL_DIRECTORY = "retrieval"
VERDICT_DIRECTORY = "verdict"
PER_QUERY_DIRECTORY = "per_query"
VERDICT_PER_CASE_DIRECTORY = "verdict_per_case"
AGENT_TRANSCRIPT_DIRECTORY = "agent_transcripts"

type _RowsByTable = Mapping[str, Sequence[Mapping[str, CaseOutcomeCell]]]


class ParquetResultSink:
    def __init__(self, runs_root: Path, manifest: RunManifest) -> None:
        if not runs_root.is_dir():
            raise InvalidConfigurationError(f"the runs root {runs_root} does not exist")
        self._destination = runs_root / manifest.run_id
        self._manifest = manifest
        self._rows_by_table: dict[str, list[dict[str, ResultCell]]] = {}
        self._verdict_rows_by_table: dict[str, list[dict[str, ResultCell]]] = {}
        self._query_outcome_rows_by_table: dict[str, list[dict[str, ResultCell]]] = {}
        self._case_outcome_rows_by_table: dict[str, list[dict[str, CaseOutcomeCell]]] = {}
        self._agent_transcript_lines_by_file: dict[str, list[str]] = {}

    def record_retrieval(
        self, run_configuration: RunConfiguration, metrics: RetrievalMetrics
    ) -> None:
        table = results_table_name(run_configuration)
        row = dict(retrieval_result_row(run_configuration, metrics))
        self._rows_by_table.setdefault(table, []).append(row)

    def record_verdict(self, run_configuration: RunConfiguration, metrics: VerdictMetrics) -> None:
        table = results_table_name(run_configuration)
        row = dict(verdict_result_row(run_configuration, metrics))
        self._verdict_rows_by_table.setdefault(table, []).append(row)

    def record_query_outcomes(
        self, run_configuration: RunConfiguration, outcomes: Sequence[QueryOutcome]
    ) -> None:
        table = results_table_name(run_configuration)
        rows = [dict(row) for row in query_outcome_rows(run_configuration, outcomes)]
        self._query_outcome_rows_by_table.setdefault(table, []).extend(rows)

    def record_case_outcomes(
        self, run_configuration: RunConfiguration, outcomes: Sequence[CaseOutcome]
    ) -> None:
        table = results_table_name(run_configuration)
        rows = [dict(row) for row in case_outcome_rows(run_configuration, outcomes)]
        self._case_outcome_rows_by_table.setdefault(table, []).extend(rows)

    def record_agent_loop_logs(
        self, run_configuration: RunConfiguration, logs: Sequence[AgentLoopLog]
    ) -> None:
        """Kept as their lines from here on, so a long run holds each tool output abridged rather
        than whole until it commits."""
        lines = [agent_transcript_line(run_configuration, log) for log in logs]
        file_name = agent_transcript_file_name(run_configuration)
        self._agent_transcript_lines_by_file.setdefault(file_name, []).extend(lines)

    def commit(self) -> None:
        """Writes the manifest and every table into a temporary directory, then renames it.

        The rename is the commit: a reader either finds a complete run directory or finds nothing.
        """
        if self._destination.exists():
            raise SliceAlreadyWrittenError(
                f"{self._destination} already holds a run; a results table is never overwritten"
            )
        staged = self._destination.with_name(f".{self._destination.name}.partial")
        try:
            _clear(staged)
            staged.mkdir(parents=True)
            _write_manifest(staged / MANIFEST_NAME, self._manifest)
            _write_tables(staged / RETRIEVAL_DIRECTORY, self._rows_by_table)
            _write_tables(staged / VERDICT_DIRECTORY, self._verdict_rows_by_table)
            _write_tables(staged / PER_QUERY_DIRECTORY, self._query_outcome_rows_by_table)
            _write_tables(staged / VERDICT_PER_CASE_DIRECTORY, self._case_outcome_rows_by_table)
            _write_lines(staged / AGENT_TRANSCRIPT_DIRECTORY, self._agent_transcript_lines_by_file)
            staged.replace(self._destination)
        finally:
            _clear(staged)


def _write_tables(directory: Path, rows_by_table: _RowsByTable) -> None:
    """A mode that recorded nothing leaves no directory: an empty one reads as a sweep that ran
    and measured zero, rather than one that never ran that mode at all."""
    if not rows_by_table:
        return
    directory.mkdir()
    for table, rows in sorted(rows_by_table.items()):
        _write_parquet(rows, directory / f"{table}.parquet")


def _write_lines(directory: Path, lines_by_file: Mapping[str, Sequence[str]]) -> None:
    """As `_write_tables`: a run with no agent loop in it leaves no directory."""
    if not lines_by_file:
        return
    directory.mkdir()
    for file_name, lines in sorted(lines_by_file.items()):
        _write_text_durably(directory / file_name, "".join(f"{line}\n" for line in lines))


def _write_manifest(destination: Path, manifest: RunManifest) -> None:
    payload = asdict(manifest) | {"started_at_utc": manifest.started_at_utc.isoformat()}
    _write_text_durably(destination, json.dumps(payload, indent=2, sort_keys=True))


def _write_text_durably(destination: Path, text: str) -> None:
    destination.write_text(text, encoding="utf-8", newline="\n")
    with destination.open("r+b") as handle:  # Windows flushes only a handle open for writing
        os.fsync(handle.fileno())


def _write_parquet(rows: Sequence[Mapping[str, CaseOutcomeCell]], destination: Path) -> None:
    columns = sorted({name for row in rows for name in row})
    table = pa.table({name: [row.get(name) for row in rows] for name in columns})
    connection = duckdb.connect(":memory:")
    try:
        connection.register("results", table)
        connection.execute("COPY results TO ? (FORMAT PARQUET)", [str(destination)])
    finally:
        connection.close()
    with destination.open("r+b") as handle:  # Windows flushes only a handle open for writing
        os.fsync(handle.fileno())


def _clear(directory: Path) -> None:
    if not directory.exists():
        return
    for path in sorted(directory.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    directory.rmdir()
