"""The cases a mode-E cell is answered on, drawn one way for everything that answers them.

`run verdicts` puts a cell's cases to a generator and `run controls` to C1 and C2. A control that
answered other cases than the arms in its cell would answer other questions, and its mean beside
theirs would compare nothing; so the draw is written here once, from the reporting split, and both
runners read it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.domain.case_sampling import draw_stratified_cases
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, SplitRole
from bakeoff.domain.sweep_plan import SweepPlan
from bakeoff.domain.verdict_scoring import explain_why_a_cell_cannot_be_wrong

CASE_SAMPLE_SEED_PATH = "generator.mode_e_case_sample_seed"

type CasesByCell = Mapping[tuple[int, QueryClass], tuple[EvaluationQuery, ...]]


@dataclass(frozen=True, slots=True)
class CaseDraw:
    queries: tuple[EvaluationQuery, ...]
    split: QuerySplit
    cases_per_cell: int | None
    """A stratified subset of each cell's reporting split, or the whole split when None."""
    seed: int

    @classmethod
    def from_protocol(
        cls,
        protocol: ProtocolConstants,
        queries: tuple[EvaluationQuery, ...],
        split: QuerySplit,
        cases_per_cell: int | None,
    ) -> CaseDraw:
        return cls(
            queries=queries,
            split=split,
            cases_per_cell=cases_per_cell,
            seed=protocol.require_integer(CASE_SAMPLE_SEED_PATH),
        )

    def reporting_queries_of(self, corpus_id: str) -> tuple[EvaluationQuery, ...]:
        """Every query of the corpus on the reporting side, whichever class or rung it is for."""
        return tuple(
            query
            for query in self.queries
            if query.corpus_id == corpus_id and self.split.role_of(query) is SplitRole.REPORTING
        )

    def cases_of_every_cell(self, plan: SweepPlan) -> CasesByCell:
        """Every cell's cases, before anything answers any of them.

        A cell the verdict scorer cannot score (ARCHITECTURE 20) would otherwise be refused only
        after every earlier cell was answered, so it is refused here, and the cells that cannot be
        wrong are named together so one run says all of them.
        """
        cases_by_cell = {
            (rung_size, query_class): self._cases_of(plan.corpus_id, rung_size, query_class)
            for rung_size, query_class in plan.cells
        }
        unscorable = [
            f"{plan.corpus_id}/{query_class.value}/{rung_size}: {reason}"
            for (rung_size, query_class), cases in cases_by_cell.items()
            if (reason := explain_why_a_cell_cannot_be_wrong(query.expected for query in cases))
        ]
        if unscorable:
            raise InvalidConfigurationError(
                "nothing was answered, because no verdict row could be written for "
                + "; ".join(unscorable)
                + ". Leave those classes out of the run"
            )
        return cases_by_cell

    def _cases_of(
        self, corpus_id: str, rung_size: int, query_class: QueryClass
    ) -> tuple[EvaluationQuery, ...]:
        """The reporting split of the cell, authored at or below its rung, and subset if asked."""
        reporting = tuple(
            query
            for query in self.queries
            if query.corpus_id == corpus_id
            and query.query_class is query_class
            and query.minimum_rung <= rung_size
            and self.split.role_of(query) is SplitRole.REPORTING
        )
        if not reporting:
            raise InvalidConfigurationError(
                f"{corpus_id}/{query_class.value}/{rung_size} has no reporting queries"
            )
        if self.cases_per_cell is None:
            return tuple(sorted(reporting, key=lambda query: query.query_id))
        return draw_stratified_cases(
            reporting,
            self.cases_per_cell,
            seed=self.seed,
            draw_name=f"{corpus_id}/{query_class.value}/{rung_size}",
        )
