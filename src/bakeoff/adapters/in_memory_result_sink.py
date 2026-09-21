"""The test double: the same all-or-nothing contract with nothing on disk."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.metrics import RetrievalMetrics, VerdictMetrics
from bakeoff.domain.result_rows import ResultCell, results_table_name, retrieval_result_row
from bakeoff.domain.run_configuration import RunConfiguration


class InMemoryResultSink:
    def __init__(self) -> None:
        self._pending: list[tuple[str, Mapping[str, ResultCell]]] = []
        self._committed: dict[str, list[Mapping[str, ResultCell]]] = {}

    def record_retrieval(
        self, run_configuration: RunConfiguration, metrics: RetrievalMetrics
    ) -> None:
        self._pending.append(
            (
                results_table_name(run_configuration),
                retrieval_result_row(run_configuration, metrics),
            )
        )

    def record_verdict(self, run_configuration: RunConfiguration, metrics: VerdictMetrics) -> None:
        raise NotImplementedError(
            "mode E has no results table until the generators exist in phase 6"
        )

    def commit(self) -> None:
        for table, row in self._pending:
            self._committed.setdefault(table, []).append(row)
        self._pending.clear()

    def rows_of(self, table: str) -> Sequence[Mapping[str, ResultCell]]:
        """Committed rows only: what was recorded and never committed was never written."""
        return tuple(self._committed.get(table, ()))

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._committed))
