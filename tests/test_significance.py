"""Paired comparisons within one cell. Every expected value here is computed by hand.

The significance tests decide which arm the final report calls a winner, so a silent bug here
would not show up as a wrong number: it would show up as the wrong architecture recommended.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.significance import (
    CellMeasurements,
    MetricScale,
    PerArmMeasurements,
    SignificanceSettings,
    compare_paired_arms,
    exact_mcnemar_p_value,
    holm_bonferroni_significance,
    mean_over_seed_clusters,
    minimum_detectable_difference,
    paired_bootstrap_interval,
    seeds_won_and_lost,
)

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=2000,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)


def cell_of(
    scale: MetricScale,
    value_by_query_id_by_arm: Mapping[str, Mapping[str, float]],
    cluster_id_by_query_id: Mapping[str, str] | None = None,
) -> CellMeasurements:
    """Every arm measured on the same queries. Without a cluster map each query is its own seed."""
    query_ids = sorted(next(iter(value_by_query_id_by_arm.values())))
    return CellMeasurements(
        cell_id="ait_lds/POINT_LOOKUP/1000",
        metric_name="hit_at_10",
        scale=scale,
        cluster_id_by_query_id=cluster_id_by_query_id
        or {query_id: query_id for query_id in query_ids},
        per_arm=tuple(
            PerArmMeasurements(arm_id=arm_id, value_by_query_id=dict(values))
            for arm_id, values in sorted(value_by_query_id_by_arm.items())
        ),
    )


def test_exact_mcnemar_counts_only_the_clusters_where_the_arms_disagree() -> None:
    # 10 clusters the first arm wins, 2 the second wins, 6 both arms get right.
    # Two-sided exact binomial over the 12 discordant clusters:
    #   2 x (C(12,0) + C(12,1) + C(12,2)) / 2**12  =  2 x 79 / 4096  =  0.03857421875
    first_arm_wins = {f"q{index}": 1.0 for index in range(10)}
    second_arm_wins = {f"q{index}": 1.0 for index in range(10, 12)}
    both_agree = {f"q{index}": 1.0 for index in range(12, 18)}
    losses = {query_id: 0.0 for query_id in first_arm_wins | second_arm_wins}

    cell = cell_of(
        MetricScale.BINARY,
        {
            "a1_bm25": losses | first_arm_wins | both_agree,
            "c3_recency": losses | second_arm_wins | both_agree,
        },
    )

    assert exact_mcnemar_p_value(cell, "a1_bm25", "c3_recency") == pytest.approx(0.03857421875)


def test_paraphrases_of_one_seed_count_once_rather_than_once_each() -> None:
    # q1a/q1b/q1c paraphrase one seed and the first arm wins all three; q2 the second arm wins.
    # Counted by query that reads as 3 wins against 1 (p = 2 x 5/16 = 0.625). Counted by seed
    # cluster it is one seed each way, which is no evidence about either arm at all.
    cell = cell_of(
        MetricScale.BINARY,
        {
            "a1_bm25": {"q1a": 1.0, "q1b": 1.0, "q1c": 1.0, "q2": 0.0},
            "c3_recency": {"q1a": 0.0, "q1b": 0.0, "q1c": 0.0, "q2": 1.0},
        },
        cluster_id_by_query_id={"q1a": "s1", "q1b": "s1", "q1c": "s1", "q2": "s2"},
    )

    assert exact_mcnemar_p_value(cell, "a1_bm25", "c3_recency") == pytest.approx(1.0)


def test_two_arms_that_never_disagree_are_no_evidence_of_a_difference() -> None:
    cell = cell_of(
        MetricScale.BINARY,
        {"a1_bm25": {"q1": 1.0, "q2": 0.0}, "c3_recency": {"q1": 1.0, "q2": 0.0}},
    )

    assert exact_mcnemar_p_value(cell, "a1_bm25", "c3_recency") == pytest.approx(1.0)


def test_the_bootstrap_interval_of_a_constant_difference_is_that_difference() -> None:
    # Every cluster differs by exactly 0.25, so every resample of the clusters has mean difference
    # 0.25 whatever it draws. It is the one bootstrap whose interval can be written down by hand.
    ahead = {f"q{index}": 0.75 for index in range(8)}
    behind = {f"q{index}": 0.50 for index in range(8)}
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": ahead, "c3_recency": behind})

    interval = paired_bootstrap_interval(cell, "a1_bm25", "c3_recency", SETTINGS)

    assert interval.lower == pytest.approx(0.25)
    assert interval.upper == pytest.approx(0.25)
    assert interval.is_entirely_above_zero


def test_two_arms_that_measured_identically_leave_an_interval_on_zero() -> None:
    same = {f"q{index}": 0.4 for index in range(8)}
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": dict(same), "c3_recency": dict(same)})

    interval = paired_bootstrap_interval(cell, "a1_bm25", "c3_recency", SETTINGS)

    assert interval.lower == pytest.approx(0.0)
    assert interval.upper == pytest.approx(0.0)
    assert not interval.excludes_zero


def test_an_arm_ahead_on_every_seed_clears_zero_and_the_arm_behind_does_not() -> None:
    ahead = {f"q{index}": 0.5 + index / 100 for index in range(20)}
    behind = {f"q{index}": 0.1 + index / 100 for index in range(20)}
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": ahead, "c3_recency": behind})

    won = paired_bootstrap_interval(cell, "a1_bm25", "c3_recency", SETTINGS)
    lost = paired_bootstrap_interval(cell, "c3_recency", "a1_bm25", SETTINGS)

    assert won.is_entirely_above_zero
    assert lost.excludes_zero
    assert not lost.is_entirely_above_zero


def test_the_same_seed_draws_the_same_interval_twice() -> None:
    cell = cell_of(
        MetricScale.CONTINUOUS,
        {
            "a1_bm25": {f"q{index}": index / 10 for index in range(10)},
            "c3_recency": {f"q{index}": index / 13 for index in range(10)},
        },
    )

    first = paired_bootstrap_interval(cell, "a1_bm25", "c3_recency", SETTINGS)
    second = paired_bootstrap_interval(cell, "a1_bm25", "c3_recency", SETTINGS)

    assert (first.lower, first.upper) == (second.lower, second.upper)


def test_holm_bonferroni_keeps_more_than_bonferroni_would_and_still_refuses_the_rest() -> None:
    # Three comparisons, alpha 0.05. Holm steps down the sorted p-values:
    #   0.010 against 0.05/3 = 0.01667  -> significant
    #   0.024 against 0.05/2 = 0.025    -> significant (plain Bonferroni would refuse it)
    #   0.200 against 0.05/1 = 0.05     -> not significant
    significant = holm_bonferroni_significance(
        {"c3_recency": 0.010, "a2_dense": 0.024, "a3_hybrid": 0.200}, alpha=0.05
    )

    assert significant == {"c3_recency": True, "a2_dense": True, "a3_hybrid": False}


def test_once_one_comparison_survives_every_larger_one_survives_with_it() -> None:
    # 0.031 clears the last threshold of 0.05 on its own, but 0.030 already failed at 0.025 and
    # the step-down stops there. Testing each p-value against its own threshold would call the
    # weaker comparison significant and the stronger one not.
    significant = holm_bonferroni_significance(
        {"c3_recency": 0.010, "a2_dense": 0.030, "a3_hybrid": 0.031}, alpha=0.05
    )

    assert significant == {"c3_recency": True, "a2_dense": False, "a3_hybrid": False}


def test_arms_measured_on_different_queries_are_refused_rather_than_averaged() -> None:
    with pytest.raises(InvalidConfigurationError, match="q3"):
        cell_of(
            MetricScale.CONTINUOUS,
            {
                "a1_bm25": {"q1": 1.0, "q2": 0.0, "q3": 1.0},
                "c3_recency": {"q1": 1.0, "q2": 1.0},
            },
        )


def test_a_query_with_no_seed_cluster_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="q2"):
        cell_of(
            MetricScale.CONTINUOUS,
            {"a1_bm25": {"q1": 1.0, "q2": 0.0}, "c3_recency": {"q1": 0.0, "q2": 1.0}},
            cluster_id_by_query_id={"q1": "s1"},
        )


def test_a_binary_metric_holding_anything_but_a_hit_or_a_miss_is_refused() -> None:
    # A mean that leaked in where an outcome belongs would be counted as a win by McNemar and
    # never questioned, because 0.6 > 0.4 reads exactly like 1.0 > 0.0.
    with pytest.raises(InvalidConfigurationError, match="0.6"):
        cell_of(
            MetricScale.BINARY,
            {"a1_bm25": {"q1": 0.6, "q2": 0.0}, "c3_recency": {"q1": 0.0, "q2": 1.0}},
        )


def test_a_cell_holding_one_arm_has_nothing_to_compare_it_against() -> None:
    with pytest.raises(InvalidConfigurationError, match="two arms"):
        cell_of(MetricScale.CONTINUOUS, {"a1_bm25": {"q1": 1.0}})


def test_the_settings_are_read_from_the_protocol_and_not_restated_here(
    protocol: ProtocolConstants,
) -> None:
    settings = SignificanceSettings.from_protocol(protocol)

    assert settings.alpha == protocol.require_decimal("significance.alpha")
    assert settings.bootstrap_resamples == protocol.require_integer(
        "significance.bootstrap_resamples"
    )
    assert settings.bootstrap_seed == protocol.require_integer("significance.bootstrap_seed")


def test_a_protocol_naming_a_test_this_module_does_not_implement_is_refused(
    protocol: ProtocolConstants,
) -> None:
    # The protocol can freeze a different test tomorrow. What it must never do is freeze one and
    # be scored by another, which is what a silent mismatch here would produce.
    asking_for_the_approximation = replace(
        protocol,
        entries=dict(protocol.entries)
        | {
            "significance.binary_test": replace(
                protocol.require_entry("significance.binary_test"),
                value="chi_squared_mcnemar",
            )
        },
    )

    with pytest.raises(InvalidConfigurationError, match="chi_squared_mcnemar"):
        SignificanceSettings.from_protocol(asking_for_the_approximation)


def test_comparing_an_arm_pair_the_other_way_round_mirrors_it_exactly() -> None:
    # Drawing each direction its own resamples would let one arm beat the other and lose to it in
    # the same cell, decided by nothing but which draws each direction happened to get.
    cell = cell_of(
        MetricScale.CONTINUOUS,
        {
            "a1_bm25": {f"q{index}": index / 10 for index in range(12)},
            "c3_recency": {f"q{index}": index / 17 for index in range(12)},
        },
    )

    forward = compare_paired_arms(cell, "a1_bm25", "c3_recency", SETTINGS)
    backward = compare_paired_arms(cell, "c3_recency", "a1_bm25", SETTINGS)

    assert forward.mean_difference == pytest.approx(-backward.mean_difference)
    assert forward.p_value == pytest.approx(backward.p_value)
    assert forward.confidence_interval is not None
    assert backward.confidence_interval is not None
    assert forward.confidence_interval.lower == pytest.approx(-backward.confidence_interval.upper)
    assert forward.confidence_interval.upper == pytest.approx(-backward.confidence_interval.lower)


def test_one_arm_measured_twice_in_a_cell_is_refused() -> None:
    # Two configurations of one arm would enter Holm's family as an extra comparison and tighten
    # the correction on a difference of an arm against itself. The protocol reports one
    # configuration per arm per cell for exactly this reason.
    with pytest.raises(InvalidConfigurationError, match="a1_bm25"):
        CellMeasurements(
            cell_id="ait_lds/POINT_LOOKUP/1000",
            metric_name="mrr",
            scale=MetricScale.CONTINUOUS,
            cluster_id_by_query_id={"q1": "s1"},
            per_arm=(
                PerArmMeasurements(arm_id="a1_bm25", value_by_query_id={"q1": 0.5}),
                PerArmMeasurements(arm_id="a1_bm25", value_by_query_id={"q1": 0.9}),
            ),
        )


# ---- the minimum detectable difference (protocol 4.4) -------------------------------------------


def test_the_minimum_detectable_difference_reads_the_spread_of_the_paired_differences() -> None:
    # per-cluster differences 0.1, 0.3, 0.1, 0.3: sample SD = sqrt(4 x 0.01 / 3) = 0.1154700538
    # standard error = 0.1154700538 / sqrt(4) = 0.0577350269
    # z(0.975) + z(0.80) = 1.9599639845 + 0.8416212336 = 2.8015852181
    # MDD = 2.8015852181 x 0.0577350269 = 0.1617496...
    cell = cell_of(
        MetricScale.CONTINUOUS,
        {
            "a1_bm25": {"q1": 0.6, "q2": 0.8, "q3": 0.6, "q4": 0.8},
            "a2_dense": {"q1": 0.5, "q2": 0.5, "q3": 0.5, "q4": 0.5},
        },
    )

    assert minimum_detectable_difference(cell, "a1_bm25", "a2_dense", SETTINGS) == pytest.approx(
        2.8015852181 * 0.0577350269, abs=1e-9
    )


def test_the_minimum_detectable_difference_counts_seeds_not_paraphrases() -> None:
    """Two paraphrases of q1 are one seed: counted twice they would shrink the MDD by a seed that
    was never independent."""
    by_cluster = cell_of(
        MetricScale.CONTINUOUS,
        {
            "a1_bm25": {"q1a": 0.6, "q1b": 0.6, "q2": 0.8, "q3": 0.6, "q4": 0.8},
            "a2_dense": {"q1a": 0.5, "q1b": 0.5, "q2": 0.5, "q3": 0.5, "q4": 0.5},
        },
        {"q1a": "q1", "q1b": "q1", "q2": "q2", "q3": "q3", "q4": "q4"},
    )

    assert minimum_detectable_difference(
        by_cluster, "a1_bm25", "a2_dense", SETTINGS
    ) == pytest.approx(2.8015852181 * 0.0577350269, abs=1e-9)


def test_a_minimum_detectable_difference_needs_two_seeds_to_have_a_spread() -> None:
    cell = cell_of(MetricScale.CONTINUOUS, {"a1_bm25": {"q1": 0.6}, "a2_dense": {"q1": 0.5}})

    with pytest.raises(InvalidConfigurationError, match="two seed clusters"):
        minimum_detectable_difference(cell, "a1_bm25", "a2_dense", SETTINGS)


def test_two_arms_that_never_differ_leave_the_minimum_detectable_difference_unestimated() -> None:
    """Every per-cluster difference is 0, so the sample SD is 0 and the formula would claim this
    cell resolves any difference at all. It resolves nothing: it measured no spread."""
    cell = cell_of(
        MetricScale.BINARY,
        {
            "a1_bm25": {"q1": 1.0, "q2": 0.0, "q3": 1.0},
            "a2_dense": {"q1": 1.0, "q2": 0.0, "q3": 1.0},
        },
    )

    assert minimum_detectable_difference(cell, "a1_bm25", "a2_dense", SETTINGS) is None


def test_a_difference_equal_on_every_seed_leaves_no_minimum_detectable_difference() -> None:
    # 0.6 - 0.5, 0.8 - 0.7 and 0.3 - 0.2 are each 0.1 on paper and three different floats in the
    # machine (0.09999999999999998, 0.10000000000000009, 0.09999999999999998). Their sample SD is
    # about 6e-17, which is rounding, not spread: read literally it would print an MDD of 0.000.
    cell = cell_of(
        MetricScale.CONTINUOUS,
        {
            "a1_bm25": {"q1": 0.6, "q2": 0.8, "q3": 0.3},
            "a2_dense": {"q1": 0.5, "q2": 0.7, "q3": 0.2},
        },
    )

    assert minimum_detectable_difference(cell, "a1_bm25", "a2_dense", SETTINGS) is None


def test_the_mean_over_seed_clusters_counts_a_seed_and_its_paraphrases_once() -> None:
    # Cluster s1 holds q1a and q1b (0.9 and 0.7, so 0.8 as one seed); s2 holds q2 alone (0.2).
    # Over seeds: (0.8 + 0.2) / 2 = 0.5. Over queries it would be (0.9 + 0.7 + 0.2) / 3 = 0.6.
    assert mean_over_seed_clusters(
        {"q1a": 0.9, "q1b": 0.7, "q2": 0.2}, {"q1a": "s1", "q1b": "s1", "q2": "s2"}
    ) == pytest.approx(0.5)


def test_the_mean_over_seed_clusters_is_what_the_paired_difference_is_a_difference_of() -> None:
    """The mean difference a paired test reports is exactly one arm's seed mean minus the other's,
    which is what lets a table print both beside each other without contradicting itself."""
    clusters = {"q1a": "s1", "q1b": "s1", "q2": "s2", "q3": "s3"}
    ours = {"q1a": 1.0, "q1b": 1.0, "q2": 0.0, "q3": 0.0}
    theirs = {"q1a": 0.0, "q1b": 0.0, "q2": 1.0, "q3": 1.0}
    cell = CellMeasurements(
        cell_id="ait_lds/POINT_LOOKUP/1000",
        metric_name="mrr",
        scale=MetricScale.CONTINUOUS,
        cluster_id_by_query_id=clusters,
        per_arm=(
            PerArmMeasurements(arm_id="a1_bm25", value_by_query_id=ours),
            PerArmMeasurements(arm_id="a2_dense", value_by_query_id=theirs),
        ),
    )

    # Seed means: a1_bm25 (1 + 0 + 0) / 3 = 1/3, a2_dense (0 + 1 + 1) / 3 = 2/3; difference -1/3.
    test = compare_paired_arms(cell, "a1_bm25", "a2_dense", SETTINGS)
    assert test.mean_difference == pytest.approx(
        mean_over_seed_clusters(ours, clusters) - mean_over_seed_clusters(theirs, clusters)
    )
    assert test.mean_difference == pytest.approx(-1 / 3)


def test_the_mean_over_seed_clusters_of_nothing_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="no queries"):
        mean_over_seed_clusters({}, {})


def test_the_power_comes_from_the_protocol(protocol: ProtocolConstants) -> None:
    settings = SignificanceSettings.from_protocol(protocol)

    assert settings.minimum_detectable_difference_power == pytest.approx(0.80)


def test_seeds_won_and_lost_averages_paraphrases_into_their_seed_first() -> None:
    # Seed s1: two paraphrases, first side right on one (0.5) against none (0.0): a win.
    # Seed s2: one query, second side right only: a loss. Seed s3: both right: a tie.
    seeds = seeds_won_and_lost(
        [
            ("q1", True, False),
            ("q1b", False, False),
            ("q2", False, True),
            ("q3", True, True),
        ],
        {"q1": "s1", "q1b": "s1", "q2": "s2", "q3": "s3"},
    )

    assert (seeds.seed_count, seeds.won_seed_count, seeds.lost_seed_count) == (3, 1, 1)
