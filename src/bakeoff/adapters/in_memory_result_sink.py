"""The test double: the same all-or-nothing contract with nothing on disk."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.metrics import RetrievalMetrics, VerdictMetrics
from bakeoff.domain.result_rows import (
    ResultCell,
    results_table_name,
    retrieval_result_row,
    verdict_result_row,
)
from bakeoff.domain.run_configuration import RunConfiguration

_RETRIEVAL = "retrieval"
_VERDICT = "verdict"


class InMemoryResultSink:
    def __init__(self) -> None:
        self._pending: list[tuple[str, str, Mapping[str, ResultCell]]] = []
        self._committed: dict[tuple[str, str], list[Mapping[str, ResultCell]]] = {}

    def record_retrieval(
        self, run_configuration: RunConfiguration, metrics: RetrievalMetrics
    ) -> None:
        self._pending.append(
            (
                _RETRIEVAL,
                results_table_name(run_configuration),
                retrieval_result_row(run_configuration, metrics),
            )
        )

    def record_verdict(self, run_configuration: RunConfiguration, metrics: VerdictMetrics) -> None:
        self._pending.append(
            (
                _VERDICT,
                results_table_name(run_configuration),
                verdict_result_row(run_configuration, metrics),
            )
        )

    def commit(self) -> None:
        for mode, table, row in self._pending:
            self._committed.setdefault((mode, table), []).append(row)
        self._pending.clear()

    def rows_of(self, table: str) -> Sequence[Mapping[str, ResultCell]]:
        """Committed rows only: what was recorded and never committed was never written."""
        return tuple(self._committed.get((_RETRIEVAL, table), ()))

    def verdict_rows_of(self, table: str) -> Sequence[Mapping[str, ResultCell]]:
        """Kept apart from the retrieval rows of the same cell, as they are on disk: the two have
        different columns, and one list holding both is a list nothing can read as a table."""
        return tuple(self._committed.get((_VERDICT, table), ()))

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(sorted(table for mode, table in self._committed if mode == _RETRIEVAL))

    @property
    def verdict_table_names(self) -> tuple[str, ...]:
        return tuple(sorted(table for mode, table in self._committed if mode == _VERDICT))
