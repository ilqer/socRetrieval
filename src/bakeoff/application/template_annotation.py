from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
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
    learn_templates(all_events, miner)
    return tuple(assign_templates(all_events, miner, keep={event.event_id for event in all_events}))


def learn_templates(
    events: Iterable[NormalizedEvent], miner: TemplateMiner
) -> tuple[NormalizedEvent, ...]:
    """The first pass: trains the miner on every message and keeps each event without its text.

    What remains is all the sampling needs (identifier, time, entities, label), so a corpus of
    millions of events can be cut into rungs without holding its text in memory.
    """
    textless: list[NormalizedEvent] = []
    for event in events:
        miner.mine(event.message)
        textless.append(replace(event, message="", raw_line=""))
    return tuple(textless)


def assign_templates(
    events: Iterable[NormalizedEvent], miner: TemplateMiner, keep: Collection[str]
) -> Iterator[NormalizedEvent]:
    """The second pass: reads every message against the settled templates, in the order the first
    pass saw them, and yields the events named in `keep` with their template.

    Every message is read, not only the kept ones, because a read can still refine the miner; the
    assignments must be the ones a full second pass would give, whatever the rung keeps.
    """
    for event in events:
        assignment = miner.mine(event.message)
        if event.event_id in keep:
            yield replace(
                event,
                template_id=assignment.template_id,
                template=EventTemplate(text=assignment.template, parameters=assignment.parameters),
            )
