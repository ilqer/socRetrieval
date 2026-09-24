"""Gold: what a correct answer is, per query class, computed from the events a rung holds.

Gold is a function of (query, rung) and is never stored (ARCHITECTURE.md section 4, invariant 4):
subsampling changes which events exist, so any stored gold set is wrong at some rung.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.predicates import select_matching_events
from bakeoff.domain.queries import EvaluationQuery, FieldPredicate, QueryClass, SeedIncident


@dataclass(frozen=True, slots=True)
class GoldGroup:
    """Events that count as one finding: a precedent incident (run, step) or one chain step.

    A group is found when any one member is retrieved, so the scorer needs the grouping and not
    only the flat list.
    """

    group_id: str
    event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GoldSet:
    event_ids: tuple[str, ...]
    groups: tuple[GoldGroup, ...] = ()

    @property
    def is_null_query(self) -> bool:
        """NullQueryRequiresAbstention: an empty gold set means the right answer is to abstain."""
        return not self.event_ids

    def event_ids_in_coverage_order(self) -> tuple[str, ...]:
        """Every group's earliest event, then every group's second, and so on.

        Cut at any depth, this list finds as many groups as that depth allows, and every member is
        still gold, so it is the ceiling for the group metrics and the event metrics at once. Time
        order is not: a long first step fills a top ten on its own. Gold with no groups (a point
        lookup, where each event is its own finding) keeps its time order.
        """
        if not self.groups:
            return self.event_ids
        longest_group_size = max(len(group.event_ids) for group in self.groups)
        return tuple(
            group.event_ids[position]
            for position in range(longest_group_size)
            for group in self.groups
            if position < len(group.event_ids)
        )


def compute_gold(query: EvaluationQuery, rung_events: Iterable[NormalizedEvent]) -> GoldSet:
    """The gold set of one query at the rung whose events are given."""
    if query.query_class is QueryClass.POINT_LOOKUP:
        if query.predicate is None:
            raise InvalidConfigurationError(f"{query.query_id}: a point lookup needs a predicate")
        return point_lookup_gold(query.predicate, rung_events)
    if query.seed is None:
        raise InvalidConfigurationError(f"{query.query_id}: {query.query_class.value} needs a seed")
    if query.query_class is QueryClass.PRECEDENT:
        return precedent_gold(query.seed, rung_events)
    return chain_gold(query.seed, rung_events)


def point_lookup_gold(predicate: FieldPredicate, rung_events: Iterable[NormalizedEvent]) -> GoldSet:
    """Every event of the rung the predicate matches: exact and complete by construction."""
    matched = select_matching_events(predicate, rung_events)
    return GoldSet(event_ids=tuple(event.event_id for event in _in_time_order(matched)))


def precedent_gold(seed: SeedIncident, rung_events: Iterable[NormalizedEvent]) -> GoldSet:
    """Attack events of any other run that carry one of the seed's step labels.

    Excludes the seed run (PrecedentExcludesSeedRun): without it a retriever that ranks by recency
    or by entity finds the seed's own neighbouring events and looks like it found a precedent.
    Events group into incidents by (run, step).
    """
    wanted_steps = set(seed.step_labels)
    matched = [
        event
        for event in rung_events
        if event.labels is not None
        and event.labels.step_label in wanted_steps
        and event.labels.run_id != seed.run_id
    ]
    return _group_into_findings(
        _in_time_order(matched), lambda event: _label_of(event, include_run=True)
    )


def chain_gold(seed: SeedIncident, rung_events: Iterable[NormalizedEvent]) -> GoldSet:
    """Every attack-labelled event of the seed's run that the rung holds, in time order.

    Steps are the distinct step labels among them, in order of first appearance. A step the rung
    lacks is absent from gold rather than counted as missed, so the chain stays honest at each
    rung (protocol section 4.2).
    """
    matched = [
        event
        for event in rung_events
        if event.labels is not None and event.labels.run_id == seed.run_id
    ]
    return _group_into_findings(
        _in_time_order(matched), lambda event: _label_of(event, include_run=False)
    )


def _in_time_order(events: Iterable[NormalizedEvent]) -> list[NormalizedEvent]:
    return sorted(events, key=lambda event: (event.timestamp_utc, event.event_id))


def _label_of(event: NormalizedEvent, *, include_run: bool) -> str:
    labels = event.labels
    if labels is None:
        raise InvalidConfigurationError(f"{event.event_id} carries no attack label")
    return f"{labels.run_id}/{labels.step_label}" if include_run else labels.step_label


def _group_into_findings(
    events_in_time_order: list[NormalizedEvent], group_of: Callable[[NormalizedEvent], str]
) -> GoldSet:
    event_ids_by_group: dict[str, list[str]] = {}
    for event in events_in_time_order:
        event_ids_by_group.setdefault(group_of(event), []).append(event.event_id)
    return GoldSet(
        event_ids=tuple(event.event_id for event in events_in_time_order),
        groups=tuple(
            GoldGroup(group_id, tuple(event_ids))
            for group_id, event_ids in event_ids_by_group.items()
        ),
    )
