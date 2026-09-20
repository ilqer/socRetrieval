from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from bakeoff.application.ports import TemplateMiner
from bakeoff.domain.events import NormalizedEvent


@dataclass(frozen=True, slots=True)
class TemplatedEvents:
    events: tuple[NormalizedEvent, ...]
    templates: Mapping[str, str]
    """template_id to template text, for every identifier an event carries."""


def annotate_with_templates(
    events: Iterable[NormalizedEvent], miner: TemplateMiner
) -> TemplatedEvents:
    """Adds a template field to every event and never alters the message or the raw line.

    Two passes, because an online miner generalises a template as similar lines arrive: an
    assignment read in the same pass would leave early events on a template that later ones
    replaced. The first pass trains, the second reads the settled templates.
    """
    materialised = tuple(events)
    for event in materialised:
        miner.mine(event.message)
    annotated: list[NormalizedEvent] = []
    templates: dict[str, str] = {}
    for event in materialised:
        assignment = miner.mine(event.message)
        templates[assignment.template_id] = assignment.template
        annotated.append(replace(event, template_id=assignment.template_id))
    return TemplatedEvents(events=tuple(annotated), templates=MappingProxyType(templates))
