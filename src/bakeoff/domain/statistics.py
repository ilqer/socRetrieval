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


def order_agreement_tau(positions: Sequence[int]) -> float:
    """Kendall's tau of a sequence against the ascending order it should have been in.

    Every pair of entries either agrees with that order or reverses it, and tau is the balance of
    the two: 1.0 when the sequence is in order, -1.0 when it is exactly backwards, 0.0 when
    agreement and disagreement cancel. Fewer than two entries hold no pair and so no order to
    agree on, and 0.0 rather than 1.0 keeps a single entry from reading as perfect agreement.

    Positions are distinct here — each names one chain step, taken at its first mention — so the
    tie corrections of tau-b have nothing to correct and are left out.
    """
    if len(positions) < 2:
        return 0.0
    agreeing = sum(
        1
        for earlier in range(len(positions))
        for later in range(earlier + 1, len(positions))
        if positions[earlier] < positions[later]
    )
    pairs = len(positions) * (len(positions) - 1) / 2
    return (2 * agreeing - pairs) / pairs
