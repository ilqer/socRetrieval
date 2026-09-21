"""Hand-built events for tests that need a corpus shape the committed fixture does not have."""

from __future__ import annotations

from datetime import UTC, datetime

from bakeoff.domain.events import EventEntities, EventLabels, EventTemplate, NormalizedEvent

DAY = datetime(2026, 3, 1, tzinfo=UTC)


def at(clock: str) -> datetime:
    """A time of day on the fixture's date, written as HH:MM:SS."""
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return DAY.replace(hour=hours, minute=minutes, second=seconds)


def make_event(
    event_id: str,
    clock: str = "09:00:00",
    *,
    host: str = "intranet",
    user: str = "",
    process: str = "",
    source_ip: str = "",
    destination_ip: str = "",
    message: str = "message",
    severity: str = "info",
    source_system: str = "auth",
    template_id: str | None = None,
    template_text: str | None = None,
    template_parameters: tuple[str, ...] = (),
    run_id: str | None = None,
    step_label: str | None = None,
) -> NormalizedEvent:
    labels = EventLabels(run_id, step_label) if run_id and step_label else None
    # An event carries its template identifier and the text together or not at all, so a test
    # naming only the identifier gets the message as its template text.
    template = (
        EventTemplate(
            text=template_text if template_text is not None else message,
            parameters=template_parameters,
        )
        if template_id is not None
        else None
    )
    return NormalizedEvent(
        event_id=event_id,
        timestamp_utc=at(clock),
        source_system=source_system,
        severity=severity,
        message=message,
        raw_line=message,
        entities=EventEntities(host, user, process, source_ip, destination_ip, ""),
        template_id=template_id,
        template=template,
        labels=labels,
    )
