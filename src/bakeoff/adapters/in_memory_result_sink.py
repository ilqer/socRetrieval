"""The test double: the same all-or-nothing contract with nothing on disk."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.agents import AgentLoopLog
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

_RETRIEVAL = "retrieval"
_VERDICT = "verdict"
_PER_QUERY = "per_query"


class InMemoryResultSink:
    def __init__(self) -> None:
        self._pending: list[tuple[str, str, Mapping[str, ResultCell]]] = []
        self._committed: dict[tuple[str, str], list[Mapping[str, ResultCell]]] = {}
        # Apart from the rest because a per-case value may be null and no other cell may.
        self._pending_case_rows: list[tuple[str, Mapping[str, CaseOutcomeCell]]] = []
        self._committed_case_rows: dict[str, list[Mapping[str, CaseOutcomeCell]]] = {}
        self._pending_agent_loop_logs: list[tuple[str, AgentLoopLog]] = []
        self._committed_agent_loop_logs: dict[str, list[AgentLoopLog]] = {}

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

    def record_query_outcomes(
        self, run_configuration: RunConfiguration, outcomes: Sequence[QueryOutcome]
    ) -> None:
        table = results_table_name(run_configuration)
        for row in query_outcome_rows(run_configuration, outcomes):
            self._pending.append((_PER_QUERY, table, row))

    def record_case_outcomes(
        self, run_configuration: RunConfiguration, outcomes: Sequence[CaseOutcome]
    ) -> None:
        table = results_table_name(run_configuration)
        for row in case_outcome_rows(run_configuration, outcomes):
            self._pending_case_rows.append((table, row))

    def record_agent_loop_logs(
        self, run_configuration: RunConfiguration, logs: Sequence[AgentLoopLog]
    ) -> None:
        for log in logs:
            self._pending_agent_loop_logs.append((run_configuration.arm_cell_id, log))

    def commit(self) -> None:
        for mode, table, row in self._pending:
            self._committed.setdefault((mode, table), []).append(row)
        for table, case_row in self._pending_case_rows:
            self._committed_case_rows.setdefault(table, []).append(case_row)
        for arm_cell_id, log in self._pending_agent_loop_logs:
            self._committed_agent_loop_logs.setdefault(arm_cell_id, []).append(log)
        self._pending.clear()
        self._pending_case_rows.clear()
        self._pending_agent_loop_logs.clear()

    def rows_of(self, table: str) -> Sequence[Mapping[str, ResultCell]]:
        """Committed rows only: what was recorded and never committed was never written."""
        return tuple(self._committed.get((_RETRIEVAL, table), ()))

    def verdict_rows_of(self, table: str) -> Sequence[Mapping[str, ResultCell]]:
        """Kept apart from the retrieval rows of the same cell, as they are on disk: the two have
        different columns, and one list holding both is a list nothing can read as a table."""
        return tuple(self._committed.get((_VERDICT, table), ()))

    def query_outcome_rows_of(self, table: str) -> Sequence[Mapping[str, ResultCell]]:
        """One row per arm and query, committed only, like the means beside them."""
        return tuple(self._committed.get((_PER_QUERY, table), ()))

    def case_outcome_rows_of(self, table: str) -> Sequence[Mapping[str, CaseOutcomeCell]]:
        """One row per arm and mode-E case, committed only, like the verdict means beside them."""
        return tuple(self._committed_case_rows.get(table, ()))

    def agent_loop_logs_of(self, arm_cell_id: str) -> Sequence[AgentLoopLog]:
        """One log per case an agent arm's loop chose the evidence for, committed only."""
        return tuple(self._committed_agent_loop_logs.get(arm_cell_id, ()))

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(sorted(table for mode, table in self._committed if mode == _RETRIEVAL))

    @property
    def verdict_table_names(self) -> tuple[str, ...]:
        return tuple(sorted(table for mode, table in self._committed if mode == _VERDICT))
