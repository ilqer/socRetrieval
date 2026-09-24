"""A clock for timing a served model's calls without waiting on one: a quarter of a second passes
between any two readings, so a call timed from before it to after it took exactly that."""

from __future__ import annotations

from datetime import UTC, datetime


class SteppingClock:
    """A quarter of a second passes between any two readings."""

    def __init__(self) -> None:
        self._seconds = 100.0

    def now_utc(self) -> datetime:
        return datetime(2026, 9, 24, tzinfo=UTC)

    def monotonic_seconds(self) -> float:
        self._seconds += 0.25
        return self._seconds
