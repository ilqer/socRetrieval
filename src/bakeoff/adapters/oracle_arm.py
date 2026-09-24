"""C0: the oracle, which is handed gold and passes it straight through.

It fills `Retriever` rather than a port of its own because that is exactly what it is — a ranked
list of events for a query — and because the whole point of it is to be swapped in where any arm
would sit. What it measures is the ceiling: mode E run on evidence the retrieval step could not
have got wrong, so an arm's shortfall against it is the cost of retrieving rather than the cost of
reading (BUILD-PLAN phase 3 item 5).

Nothing here decides anything. Gold is `domain/gold.py`'s to define, per class, and this control
restating any part of that definition would make two answers to one question.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import Retriever
from bakeoff.domain.errors import IndexBuildError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.gold import compute_gold
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderProfile, render_event
from bakeoff.domain.retrieval import (
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
)

ORACLE_ARM_ID = "c0_oracle"

GOLD_SCORE = 1.0
"""Gold is a set, not a ranking. Every member is equally the answer, so they share one score:
scoring one above another would be a retrieval signal invented here and nowhere in the ground
truth, and an oracle that ranked gold badly would stop being the ceiling for nDCG. The order the
members are listed in is gold's own coverage order, which reads nothing but gold's groups."""


class OracleArm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._render_profile = RenderProfile.from_protocol(dependencies.protocol)
        self._options = dict(options)
        self._events: tuple[NormalizedEvent, ...] | None = None
        self._event_by_id: dict[str, NormalizedEvent] = {}

    @property
    def arm_id(self) -> str:
        return ORACLE_ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Nothing is built. Gold is a function of the rung, so the rung is what is held."""
        events = tuple(self._event_store.read(corpus_slice))
        self._events = events
        self._event_by_id = {event.event_id: event for event in events}
        return IndexStatistics(document_count=len(events), build_seconds=0.0, size_bytes=0)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        # An un-indexed oracle would compute gold against no events at all and report every
        # question as a null query, which reads as a ceiling of zero rather than as a mistake.
        if self._events is None:
            raise IndexBuildError(f"{ORACLE_ARM_ID}: retrieve before index; gold has no rung")
        started_at = self._clock.monotonic_seconds()
        # Gold is recomputed per query rather than cached: it is a function of (query, rung), and
        # a cache keyed on the query alone would survive into the next rung and be wrong there.
        gold = compute_gold(query, self._events)
        # Cut at depth like every other arm. Handing back the whole gold set would measure an
        # unlimited oracle against arms held to their top k. Cut in coverage order, not time order:
        # the list is then the ceiling for step and incident recall too (`GoldSet`).
        found = gold.event_ids_in_coverage_order()[:depth]
        elapsed_seconds = self._clock.monotonic_seconds() - started_at
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ORACLE_ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=event_id,
                    rendered_text=self._rendered(event_id),
                    score=GOLD_SCORE,
                    rank=rank,
                )
                for rank, event_id in enumerate(found, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=ORACLE_ARM_ID,
        )

    def _rendered(self, event_id: str) -> str:
        event = self._event_by_id.get(event_id)
        return render_event(event, self._render_profile) if event else ""


@register_arm(ORACLE_ARM_ID)
def build_oracle_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return OracleArm(dependencies, options)
