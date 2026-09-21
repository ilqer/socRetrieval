"""What one indexed document is made of, before anything decides how it reads.

`chunking.index_unit` is a benchmark variable, so an arm may index one event, one session window
or one fixed-length window. Gold is always event identifiers, so a chunk keeps the events it
stands for and the arm maps a hit back to them (ARCHITECTURE.md section 19).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.sampling_units import group_into_session_windows

CHUNK_ID_PREFIX = "chunk:"


class ChunkUnit(Enum):
    """The sweep set of `chunking.index_unit`, spelled as the protocol spells it."""

    NORMALISED_EVENT = "normalised_event"
    ENTITY_SESSION_WINDOW = "entity_session_window"
    FIXED_LINE_WINDOW = "fixed_25_line_window"


@dataclass(frozen=True, slots=True)
class EventChunk:
    """The events behind one document, in time order."""

    document_id: str
    events: tuple[NormalizedEvent, ...]

    def __post_init__(self) -> None:
        if not self.events:
            raise InvalidConfigurationError(f"{self.document_id}: a chunk holds no events")

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(event.event_id for event in self.events)


@dataclass(frozen=True, slots=True)
class ChunkingOptions:
    unit: ChunkUnit
    session_key_names: tuple[str, ...]
    inactivity_split_minutes: int
    fixed_window_lines: int
    fixed_window_overlap_lines: int

    def __post_init__(self) -> None:
        if self.fixed_window_overlap_lines >= self.fixed_window_lines:
            raise InvalidConfigurationError(
                f"a {self.fixed_window_lines}-line window cannot overlap the previous one by "
                f"{self.fixed_window_overlap_lines}: the windows would never advance"
            )

    @classmethod
    def from_protocol(
        cls, protocol: ProtocolConstants, unit: ChunkUnit | None = None
    ) -> ChunkingOptions:
        return cls(
            unit=unit or ChunkUnit(protocol.require_text("chunking.index_unit")),
            session_key_names=protocol.require_texts("chunking.session_window_key"),
            inactivity_split_minutes=protocol.require_integer(
                "chunking.session_inactivity_split_minutes"
            ),
            fixed_window_lines=protocol.require_integer("chunking.fixed_window_lines"),
            fixed_window_overlap_lines=protocol.require_integer(
                "chunking.fixed_window_overlap_lines"
            ),
        )


def split_into_chunks(
    events: Iterable[NormalizedEvent], options: ChunkingOptions
) -> tuple[EventChunk, ...]:
    """Cuts a rung into the units one document is built from. Never reads an attack label."""
    events_in_time_order = tuple(
        sorted(events, key=lambda event: (event.timestamp_utc, event.event_id))
    )
    if not events_in_time_order:
        return ()
    if options.unit is ChunkUnit.NORMALISED_EVENT:
        return tuple(EventChunk(event.event_id, (event,)) for event in events_in_time_order)
    if options.unit is ChunkUnit.ENTITY_SESSION_WINDOW:
        windows = group_into_session_windows(
            events_in_time_order, options.session_key_names, options.inactivity_split_minutes
        )
        return tuple(_chunk_of(window) for window in windows)
    return _fixed_line_windows(events_in_time_order, options)


def _fixed_line_windows(
    events_in_time_order: Sequence[NormalizedEvent], options: ChunkingOptions
) -> tuple[EventChunk, ...]:
    """Overlapping windows of a fixed length, so a chain straddling a boundary is not halved."""
    advance_by = options.fixed_window_lines - options.fixed_window_overlap_lines
    chunks: list[EventChunk] = []
    opens_at = 0
    while opens_at < len(events_in_time_order):
        closes_at = opens_at + options.fixed_window_lines
        chunks.append(_chunk_of(events_in_time_order[opens_at:closes_at]))
        if closes_at >= len(events_in_time_order):
            break
        opens_at += advance_by
    return tuple(chunks)


def _chunk_of(events: Sequence[NormalizedEvent]) -> EventChunk:
    """Named for the event it opens on: windows open on distinct events, so the name is unique."""
    return EventChunk(f"{CHUNK_ID_PREFIX}{events[0].event_id}", tuple(events))
