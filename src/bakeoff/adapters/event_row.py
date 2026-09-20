from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import UTC, datetime

from bakeoff.domain.events import EventEntities, EventLabels, NormalizedEvent


@dataclass(frozen=True, slots=True)
class EventRow:
    """Wire DTO between the domain and Parquet. Its field names are the storage column names.

    The timestamp is stored as a naive UTC instant: the column is named for its frame of reference
    and a zone-carrying column type would make readers depend on the local time zone.
    """

    event_id: str
    timestamp_utc: datetime
    source_system: str
    severity: str
    message: str
    raw_line: str
    template_id: str | None
    host_name: str
    user_name: str
    process_name: str
    source_ip: str
    destination_ip: str
    file_hash: str
    label_run_id: str | None
    label_step_label: str | None


EVENT_COLUMNS: tuple[str, ...] = tuple(field.name for field in fields(EventRow))


def to_event_row(event: NormalizedEvent) -> EventRow:
    labels = event.labels
    entities = event.entities
    return EventRow(
        event_id=event.event_id,
        timestamp_utc=event.timestamp_utc.astimezone(UTC).replace(tzinfo=None),
        source_system=event.source_system,
        severity=event.severity,
        message=event.message,
        raw_line=event.raw_line,
        template_id=event.template_id,
        host_name=entities.host_name,
        user_name=entities.user_name,
        process_name=entities.process_name,
        source_ip=entities.source_ip,
        destination_ip=entities.destination_ip,
        file_hash=entities.file_hash,
        label_run_id=labels.run_id if labels else None,
        label_step_label=labels.step_label if labels else None,
    )


def to_normalized_event(row: EventRow) -> NormalizedEvent:
    has_labels = row.label_run_id is not None and row.label_step_label is not None
    return NormalizedEvent(
        event_id=row.event_id,
        timestamp_utc=row.timestamp_utc.replace(tzinfo=UTC),
        source_system=row.source_system,
        severity=row.severity,
        message=row.message,
        raw_line=row.raw_line,
        template_id=row.template_id,
        entities=EventEntities(
            host_name=row.host_name,
            user_name=row.user_name,
            process_name=row.process_name,
            source_ip=row.source_ip,
            destination_ip=row.destination_ip,
            file_hash=row.file_hash,
        ),
        labels=EventLabels(run_id=row.label_run_id or "", step_label=row.label_step_label or "")
        if has_labels
        else None,
    )
