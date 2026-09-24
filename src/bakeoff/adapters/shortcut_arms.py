"""C3: the shortcut baselines, which answer questions without retrieving anything.

Built before the other arms on purpose. If a query class is solvable by ranking on the clock, or
by whoever shares the anchor's host, then that is a fact about the ground truth rather than a
result about retrieval — and it is far cheaper to learn now than after six arms exist and the
tables have been written (protocol `shortcut_check.*`).

Neither of these reads an attack label. A control that peeked at the labels would flag every class
as shortcut-solvable and tell us nothing about the corpus.

These are S1 and S2. S3 and S4 rank nothing, so they are checks on the ground truth rather than
arms, and they read the labels because the labels are what they check (`domain/shortcut_check.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import Retriever
from bakeoff.domain.events import ENTITY_FIELD_NAMES, CorpusSlice, NormalizedEvent, field_value_of
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderProfile, render_event
from bakeoff.domain.retrieval import (
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    ScoredEventId,
)

TIME_PROXIMITY_ARM_ID = "c3_time_proximity"
SAME_ENTITY_ARM_ID = "c3_same_entity"


class ShortcutArm:
    """Ranks the whole rung by one cheap signal. Subclasses supply the signal and nothing else."""

    def __init__(
        self, arm_id: str, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
        self._arm_id = arm_id
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._render_profile = RenderProfile.from_protocol(dependencies.protocol)
        self._options = dict(options)
        self._events: tuple[NormalizedEvent, ...] = ()
        self._event_by_id: dict[str, NormalizedEvent] = {}

    @property
    def arm_id(self) -> str:
        return self._arm_id

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Nothing is built. The rung itself is the index, which is the point of a shortcut."""
        self._events = tuple(self._event_store.read(corpus_slice))
        self._event_by_id = {event.event_id: event for event in self._events}
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=0)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        started_at = self._clock.monotonic_seconds()
        ranked = self.ranked_events(query)[:depth]
        elapsed_seconds = self._clock.monotonic_seconds() - started_at
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=self._arm_id,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=scored.event_id,
                    rendered_text=self._rendered(scored.event_id),
                    score=scored.score,
                    rank=rank,
                )
                for rank, scored in enumerate(ranked, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=self._arm_id,
        )

    def ranked_events(self, query: EvaluationQuery) -> tuple[ScoredEventId, ...]:
        raise NotImplementedError

    def _rendered(self, event_id: str) -> str:
        event = self._event_by_id.get(event_id)
        return render_event(event, self._render_profile) if event else ""


class TimeProximityArm(ShortcutArm):
    """S1: rank the rung by how close each event is to the anchor, and nothing else.

    Testbed attacks cluster in time, so this is the shortcut most likely to work: AIT-LDS attack
    windows run under 11 hours inside 4-6 day simulations, and CAM-LDS pauses 15 seconds between
    steps. A class this reaches within `shortcut_check.time_proximity_flag_ratio` of the best arm's
    recall is solvable by the clock.
    """

    def ranked_events(self, query: EvaluationQuery) -> tuple[ScoredEventId, ...]:
        anchor = query.anchor.timestamp_utc
        scored = [
            ScoredEventId(event_id=event.event_id, score=_closeness(event.timestamp_utc, anchor))
            for event in self._events
        ]
        # Ties break by identifier so a ranking never depends on the order the store returned.
        scored.sort(key=lambda item: (-item.score, item.event_id))
        return tuple(scored)


class SameEntityArm(ShortcutArm):
    """S2: rank by how many of the anchor event's entities each event shares.

    An event sharing none of them is not a candidate at all: padding the list with the rest of the
    rung would let a gold event count as found on no signal whatever.
    """

    def ranked_events(self, query: EvaluationQuery) -> tuple[ScoredEventId, ...]:
        anchor_event = self._event_by_id.get(query.anchor.event_id)
        if anchor_event is None:
            return ()
        anchor_time = query.anchor.timestamp_utc
        candidates = [
            (shared, _closeness(event.timestamp_utc, anchor_time), event.event_id)
            for event in self._events
            if (shared := _shared_entity_count(event, anchor_event))
        ]
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return tuple(
            ScoredEventId(event_id=event_id, score=shared / len(ENTITY_FIELD_NAMES))
            for shared, _closeness_score, event_id in candidates
        )


def _closeness(moment: datetime, anchor: datetime) -> float:
    """One at the anchor, falling away with distance, so a score is comparable inside the arm."""
    return 1.0 / (1.0 + abs((moment - anchor).total_seconds()))


def _shared_entity_count(event: NormalizedEvent, anchor_event: NormalizedEvent) -> int:
    """Entities both events name. An absent entity is the empty string and matches nothing."""
    return sum(
        1
        for field_name in sorted(ENTITY_FIELD_NAMES)
        if (value := field_value_of(event, field_name))
        and value == field_value_of(anchor_event, field_name)
    )


@register_arm(TIME_PROXIMITY_ARM_ID)
def build_time_proximity_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return TimeProximityArm(TIME_PROXIMITY_ARM_ID, dependencies, options)


@register_arm(SAME_ENTITY_ARM_ID)
def build_same_entity_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return SameEntityArm(SAME_ENTITY_ARM_ID, dependencies, options)
