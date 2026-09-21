"""How this project summarises a list of numbers, defined once.

The scorer reports a p95 latency and the bootstrap reports the bounds of an interval, and both are
percentiles. Two implementations of "percentile" in one project is two conventions, and the day
they differ the report says so in neither place.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def percentile_by_nearest_rank(values: Sequence[float], share: float) -> float:
    """Nearest rank, so every number reported is one that was actually measured."""
    if not values:
        return 0.0
    in_order = sorted(values)
    position = max(1, math.ceil(share * len(in_order)))
    return in_order[position - 1]


def mean(values: Iterable[float]) -> float:
    measured = list(values)
    return sum(measured) / len(measured) if measured else 0.0
