"""What one cell of the decision table recommends, and what it says when it recommends nothing.

An arm wins its cell only by beating **every** other arm in it (protocol `significance.win_rule`).
Beating the weakest arm is not a recommendation, and a cell with no winner says so with the tied
set rather than with whichever arm happened to score highest: the mean is the reason to look, and
the paired test is the reason to believe.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.significance import (
    CellMeasurements,
    ConfidenceInterval,
    SignificanceSettings,
    compare_paired_arms,
    holm_bonferroni_significance,
)


class TieBreak(Enum):
    """Why the tied arms are in the order they are in."""

    NOT_TIED = "not_tied"
    TOKENS_PER_CASE = "tokens_per_case"
    P95_LATENCY = "p95_latency"
    UNBROKEN = "unbroken"


@dataclass(frozen=True, slots=True)
class ArmCost:
    """What a tie is broken by: the Pareto framing of protocol `significance.win_rule`.

    Tokens per case is a mode-E measurement and is absent while a cell holds retrieval only, so a
    mode-R tie breaks on latency. Reversing the order would let a cheap arm outrank a fast one on
    a table where the token figures do not exist yet.
    """

    arm_id: str
    p95_latency_ms: float
    tokens_per_case: float | None = None


@dataclass(frozen=True, slots=True)
class ArmComparison:
    """One arm against one other, after the cell's multiplicity correction."""

    arm_id: str
    against_arm_id: str
    mean_difference: float
    p_value: float
    is_significant: bool
    confidence_interval: ConfidenceInterval | None = None

    @property
    def is_a_win(self) -> bool:
        """Ahead, significant after the cell's correction, and clear of zero where an interval
        exists (protocol `significance.win_rule`).

        All three, because each answers something the others do not. The interval alone is
        uncorrected, and Holm's threshold tightens as comparisons are spent, so an interval can
        clear zero on a comparison the correction refuses. The correction alone says the arms
        differ without saying which way. A binary metric carries no interval, and is decided by
        the other two.
        """
        if self.confidence_interval is not None:
            return self.confidence_interval.is_entirely_above_zero and self.is_significant
        return self.is_significant and self.mean_difference > 0.0


@dataclass(frozen=True, slots=True)
class CellDecision:
    """One cell's recommendation, with every comparison it rests on."""

    cell_id: str
    metric_name: str
    winning_arm_id: str | None
    tied_arm_ids: tuple[str, ...]
    tie_break: TieBreak
    comparisons: tuple[ArmComparison, ...]


def decide_cell(
    cell: CellMeasurements, costs: Sequence[ArmCost], settings: SignificanceSettings
) -> CellDecision:
    """The cell's recommendation on its primary metric.

    Every unordered pair is tested once and corrected together, because the family Holm-Bonferroni
    protects is the arms of this cell (protocol `significance.multiplicity_correction`). Testing
    both directions of a pair would count each comparison twice and tighten the correction on
    evidence that was never independent.
    """
    arm_ids = tuple(arm.arm_id for arm in cell.per_arm)
    cost_by_arm_id = _cost_by_arm_id(costs, arm_ids)
    comparisons = _corrected_comparisons(cell, arm_ids, settings)

    wins = {
        (comparison.arm_id, comparison.against_arm_id)
        for comparison in comparisons
        if comparison.is_a_win
    }
    winning = [
        arm_id
        for arm_id in arm_ids
        if all((arm_id, other) in wins for other in arm_ids if other != arm_id)
    ]
    if winning:
        return CellDecision(
            cell_id=cell.cell_id,
            metric_name=cell.metric_name,
            winning_arm_id=winning[0],
            tied_arm_ids=(),
            tie_break=TieBreak.NOT_TIED,
            comparisons=comparisons,
        )

    unbeaten = tuple(
        arm_id
        for arm_id in arm_ids
        if not any((other, arm_id) in wins for other in arm_ids if other != arm_id)
    )
    tied_arm_ids, tie_break = _ordered_by_cost(unbeaten, cost_by_arm_id)
    return CellDecision(
        cell_id=cell.cell_id,
        metric_name=cell.metric_name,
        winning_arm_id=None,
        tied_arm_ids=tied_arm_ids,
        tie_break=tie_break,
        comparisons=comparisons,
    )


def _corrected_comparisons(
    cell: CellMeasurements, arm_ids: Sequence[str], settings: SignificanceSettings
) -> tuple[ArmComparison, ...]:
    pairs = [
        (arm_id, other)
        for position, arm_id in enumerate(arm_ids)
        for other in arm_ids[position + 1 :]
    ]
    tests = {pair: compare_paired_arms(cell, *pair, settings) for pair in pairs}
    significant = holm_bonferroni_significance(
        {pair: test.p_value for pair, test in tests.items()}, settings.alpha
    )

    comparisons: list[ArmComparison] = []
    for pair, test in tests.items():
        interval = test.confidence_interval
        for arm_id, against_arm_id, sign in ((pair[0], pair[1], 1.0), (pair[1], pair[0], -1.0)):
            comparisons.append(
                ArmComparison(
                    arm_id=arm_id,
                    against_arm_id=against_arm_id,
                    mean_difference=sign * test.mean_difference,
                    p_value=test.p_value,
                    is_significant=significant[pair],
                    confidence_interval=_signed(interval, sign),
                )
            )
    return tuple(comparisons)


def _signed(interval: ConfidenceInterval | None, sign: float) -> ConfidenceInterval | None:
    """The other direction of the same interval, mirrored rather than drawn again."""
    if interval is None or sign > 0.0:
        return interval
    return ConfidenceInterval(lower=-interval.upper, upper=-interval.lower)


def _cost_by_arm_id(costs: Sequence[ArmCost], arm_ids: Sequence[str]) -> Mapping[str, ArmCost]:
    by_arm_id = {cost.arm_id: cost for cost in costs}
    missing = sorted(set(arm_ids) - set(by_arm_id))
    if missing:
        raise InvalidConfigurationError(
            f"no cost recorded for {missing}, so a tie in this cell could not be broken"
        )
    return by_arm_id


def _ordered_by_cost(
    tied_arm_ids: Sequence[str], cost_by_arm_id: Mapping[str, ArmCost]
) -> tuple[tuple[str, ...], TieBreak]:
    """Tokens per case first, then p95 latency, then nothing left to separate them by."""
    tokens_per_case = [cost_by_arm_id[arm_id].tokens_per_case for arm_id in tied_arm_ids]
    if None not in tokens_per_case and len(set(tokens_per_case)) > 1:
        return (
            tuple(
                sorted(
                    tied_arm_ids,
                    key=lambda arm_id: (cost_by_arm_id[arm_id].tokens_per_case or 0.0, arm_id),
                )
            ),
            TieBreak.TOKENS_PER_CASE,
        )
    latencies_ms = [cost_by_arm_id[arm_id].p95_latency_ms for arm_id in tied_arm_ids]
    if len(set(latencies_ms)) > 1:
        return (
            tuple(
                sorted(
                    tied_arm_ids,
                    key=lambda arm_id: (cost_by_arm_id[arm_id].p95_latency_ms, arm_id),
                )
            ),
            TieBreak.P95_LATENCY,
        )
    return tuple(sorted(tied_arm_ids)), TieBreak.UNBROKEN
