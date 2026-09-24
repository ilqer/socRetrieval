from __future__ import annotations

import time
from datetime import UTC, datetime


class SystemClock:
    """The production Clock. Tests substitute a frozen one so latency is reproducible."""

    def now_utc(self) -> datetime:
        return datetime.now(tz=UTC)

    def monotonic_seconds(self) -> float:
        """`perf_counter`, not `monotonic`: on Windows `monotonic` ticks every 15.6 ms, so a BM25
        query read as 0 ms and every latency and build time came out a multiple of the tick, which
        is too coarse to break a tie between two fast arms."""
        return time.perf_counter()
