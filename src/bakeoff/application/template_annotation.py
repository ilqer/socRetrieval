from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from bakeoff.application.ports import TemplateMiner
from bakeoff.domain.events import EventTemplate, NormalizedEvent


def annotate_with_templates(
    events: Iterable[NormalizedEvent], miner: TemplateMiner
) -> tuple[NormalizedEvent, ...]:
    """Adds the mined template to every event and never alters the message or the raw line.

    Two passes, because an online miner generalises a template as similar lines arrive: an
    assignment read in the same pass would leave early events on a template that later ones
    replaced. The first pass trains, the second reads the settled templates.

    The template text and its parameters travel on the event, because two of the four render
    profiles are made of them and a slice is immutable once written.
    """
    all_events = tuple(events)
    for event in all_events:
        miner.mine(event.message)
    events_with_templates: list[NormalizedEvent] = []
    for event in all_events:
        assignment = miner.mine(event.message)
        events_with_templates.append(
            replace(
                event,
                template_id=assignment.template_id,
                template=EventTemplate(text=assignment.template, parameters=assignment.parameters),
            )
        )
    return tuple(events_with_templates)
