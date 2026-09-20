from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RawLogRecord:
    """Wire DTO: one line as a corpus file holds it, before any interpretation."""

    source_path: str
    line_number: int
    raw_text: str
    source_system: str
