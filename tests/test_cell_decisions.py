"""Which arm a cell recommends, and what it says when it cannot recommend one.

This is the decision the final report is made of. An arm called a winner on a difference the
evidence does not support is the one failure mode that cannot be spotted by reading the table.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.domain.cell_decisions import ArmComparison, ArmCost, TieBreak, decide_cell
from bakeoff.domain.significance import (
    CellMeasurements,
    ConfidenceInterval,
    MetricScale,
    PerArmMeasurements,
    SignificanceSettings,
)

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=2000,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)


def cell_of(
    scale: MetricScale, value_by_query_id_by_arm: Mapping[str, Mapping[str, float]]
) -> CellMeasurements:
    query_ids = sorted(next(iter(value_by_query_id_by_arm.values())))
    return CellMeasurements(
        cell_id="ait_lds/POINT_LOOKUP/1000",
        metric_name="mrr",
        scale=scale,
        cluster_id_by_query_id={query_id: query_id for query_id in query_ids},
        per_arm=tuple(
            PerArmMeasurements(arm_id=arm_id, value_by_query_id=dict(values))
            for arm_id, values in sorted(value_by_query_id_by_arm.items())
        ),
    )


def costs_of(*arm_ids: str) -> tuple[ArmCost, ...]:
    return tuple(
        ArmCost(arm_id=arm_id, p95_latency_ms=float(index + 1))
        for index, arm_id in enumerate(arm_ids)
    )


def test_an_arm_ahead_of_every_other_one_wins_the_cell() -> None:
    ahead = {f"q{index}": 0.9 - index / 200 for index in range(24)}
    behind = {f"q{index}": 0.2 - index / 200 for index in range(24)}
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": ahead, "c3_recency": behind})

    decision = decide_cell(cell, costs_of("a1_bm25", "c3_recency"), SETTINGS)

    assert decision.winning_arm_id == "a1_bm25"
    assert decision.tied_arm_ids == ()
    assert decision.tie_break is TieBreak.NOT_TIED


def test_two_arms_the_evidence_cannot_separate_are_reported_as_a_tie() -> None:
    same = {f"q{index}": 0.4 for index in range(24)}
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": dict(same), "c3_recency": dict(same)})

    decision = decide_cell(cell, costs_of("c3_recency", "a1_bm25"), SETTINGS)

    assert decision.winning_arm_id is None
    # c3_recency was given the lower p95 latency, so it leads the tied set.
    assert decision.tied_arm_ids == ("c3_recency", "a1_bm25")
    assert decision.tie_break is TieBreak.P95_LATENCY


def test_an_arm_that_beats_one_rival_but_not_another_wins_nothing() -> None:
    # a1 beats c3 comfortably and matches a2. Winning some of the cell is not winning the cell.
    strong = {f"q{index}": 0.9 - index / 200 for index in range(24)}
    weak = {f"q{index}": 0.2 - index / 200 for index in range(24)}
    cell = cell_of(
        MetricScale.CONTINUOUS,
        {"a1_bm25": dict(strong), "a2_dense": dict(strong), "c3_recency": weak},
    )

    decision = decide_cell(cell, costs_of("a1_bm25", "a2_dense", "c3_recency"), SETTINGS)

    assert decision.winning_arm_id is None
    assert decision.tied_arm_ids == ("a1_bm25", "a2_dense")
    assert "c3_recency" not in decision.tied_arm_ids


def test_tokens_per_case_breaks_a_tie_before_latency_does() -> None:
    same = {f"q{index}": 0.4 for index in range(24)}
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": dict(same), "a0_long_context": dict(same)})
    costs = (
        ArmCost(arm_id="a1_bm25", p95_latency_ms=90.0, tokens_per_case=1_200.0),
        ArmCost(arm_id="a0_long_context", p95_latency_ms=10.0, tokens_per_case=98_000.0),
    )

    decision = decide_cell(cell, costs, SETTINGS)

    assert decision.tied_arm_ids == ("a1_bm25", "a0_long_context")
    assert decision.tie_break is TieBreak.TOKENS_PER_CASE


def test_a_binary_metric_is_decided_by_mcnemar_rather_than_by_an_interval() -> None:
    # 14 seeds the first arm alone gets right, 1 the second alone does: two-sided exact p is
    # 2 x (C(15,0) + C(15,1)) / 2**15 = 32/32768 = 0.0009765625, which clears alpha on its own.
    first_arm_wins = {f"q{index}": 1.0 for index in range(14)}
    second_arm_wins = {f"q{index}": 1.0 for index in range(14, 15)}
    losses = {query_id: 0.0 for query_id in first_arm_wins | second_arm_wins}
    cell = cell_of(
        MetricScale.BINARY,
        {
            "a1_bm25": losses | first_arm_wins,
            "c3_recency": losses | second_arm_wins,
        },
    )

    decision = decide_cell(cell, costs_of("a1_bm25", "c3_recency"), SETTINGS)

    assert decision.winning_arm_id == "a1_bm25"
    won = next(
        comparison
        for comparison in decision.comparisons
        if comparison.arm_id == "a1_bm25" and comparison.against_arm_id == "c3_recency"
    )
    assert won.confidence_interval is None
    assert won.p_value < 0.05


def test_a_corrected_comparison_whose_interval_still_holds_zero_is_not_a_win() -> None:
    # The two readings answer different questions and a win needs both. This is the case where
    # they could come apart: the correction passed the comparison, the interval did not.
    assert not ArmComparison(
        arm_id="a1_bm25",
        against_arm_id="c3_recency",
        mean_difference=0.04,
        p_value=0.01,
        is_significant=True,
        confidence_interval=ConfidenceInterval(lower=-0.01, upper=0.09),
    ).is_a_win


def test_an_interval_clear_of_zero_the_correction_refused_is_not_a_win_either() -> None:
    assert not ArmComparison(
        arm_id="a1_bm25",
        against_arm_id="c3_recency",
        mean_difference=0.04,
        p_value=0.03,
        is_significant=False,
        confidence_interval=ConfidenceInterval(lower=0.01, upper=0.09),
    ).is_a_win
