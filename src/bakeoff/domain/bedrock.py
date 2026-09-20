"""Bedrock: the events a query needs present wherever it is used (BedrockPresentAtMinimumRung).

Larger rungs only add background, so bedrock is pinned into the smallest rung a query is used at
and the nesting carries it upward (protocol section 4.2).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields

from bakeoff.domain.errors import BedrockMissingAtMinimumRungError
from bakeoff.domain.events import EventEntities, NormalizedEvent
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.subsampling import SamplingUnit


@dataclass(frozen=True, slots=True)
class BedrockRequirement:
    event_id: str
    minimum_rung: int


def bedrock_event_ids(query: EvaluationQuery) -> tuple[str, ...]:
    """The anchor, the seed's events and the hard negatives, without repeats, in that order."""
    seed_ids = query.seed.event_ids if query.seed is not None else ()
    ordered = (query.anchor.event_id, *seed_ids, *query.hard_negative_ids)
    return tuple(dict.fromkeys(ordered))


def bedrock_requirements(queries: Iterable[EvaluationQuery]) -> tuple[BedrockRequirement, ...]:
    """One requirement per event, at the smallest minimum rung of any query that needs it."""
    smallest_rung: dict[str, int] = {}
    for query in queries:
        for event_id in bedrock_event_ids(query):
            smallest_rung[event_id] = min(
                smallest_rung.get(event_id, query.minimum_rung), query.minimum_rung
            )
    return tuple(
        BedrockRequirement(event_id, rung) for event_id, rung in sorted(smallest_rung.items())
    )


def bedrock_digest(requirements: Iterable[BedrockRequirement]) -> str:
    """Identifies a set of requirements independent of order; empty when there are none, so a
    corpus built with no queries keeps the identity it had before queries existed."""
    lines = sorted(f"{item.event_id}@{item.minimum_rung}" for item in requirements)
    if not lines:
        return ""
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]


def pin_bedrock_units(
    units: Sequence[SamplingUnit], requirements: Iterable[BedrockRequirement]
) -> Mapping[str, int]:
    """Maps each unit holding bedrock to the smallest rung that must contain it.

    A unit is drawn whole, so pinning one event pins its whole session or attack step.
    """
    unit_of_event = {event_id: unit.unit_id for unit in units for event_id in unit.event_ids}
    pinned: dict[str, int] = {}
    for requirement in requirements:
        unit_id = unit_of_event.get(requirement.event_id)
        if unit_id is None:
            raise BedrockMissingAtMinimumRungError(
                f"bedrock event {requirement.event_id} belongs to no unit of the corpus"
            )
        pinned[unit_id] = min(
            pinned.get(unit_id, requirement.minimum_rung), requirement.minimum_rung
        )
    return pinned


def shares_an_entity(event: NormalizedEvent, anchor: NormalizedEvent) -> bool:
    """True when the two events name the same host, user, process, address or file hash, or came
    from the same template. An empty value names nothing, so two absent users share no user."""
    shared_entity = any(
        value and value == getattr(anchor.entities, field_name)
        for field_name, value in _entity_values(event.entities)
    )
    same_template = event.template_id is not None and event.template_id == anchor.template_id
    return shared_entity or same_template


def _entity_values(entities: EventEntities) -> list[tuple[str, str]]:
    return [(field.name, getattr(entities, field.name)) for field in fields(entities)]
