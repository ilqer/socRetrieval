from __future__ import annotations

import time
from datetime import UTC, datetime


class SystemClock:
    """The production Clock. Tests substitute a frozen one so latency is reproducible."""

    def now_utc(self) -> datetime:
        return datetime.now(tz=UTC)

    def monotonic_seconds(self) -> float:
        return time.monotonic()
