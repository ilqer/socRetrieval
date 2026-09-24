"""One cell of the Phase 4 tables, decided from what each query scored (protocol 4.4, 4.6, 4.8).

Every cell below is built by hand so the arithmetic can be checked on paper: twelve seed clusters,
each arm's value per query written out, and the decision the paired tests must reach.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from bakeoff.domain.cell_decisions import TieBreak
from bakeoff.domain.decision_tables import ArmInCell, CellEvidence, report_cell
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import SignificanceSettings

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=2000,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)
QUERY_IDS = tuple(f"q{index:02d}" for index in range(12))


def arm(
    arm_id: str, values: Mapping[str, float] | float, p95_latency_ms: float = 10.0
) -> ArmInCell:
    by_query_id = (
        {query_id: float(values) for query_id in QUERY_IDS}
        if isinstance(values, int | float)
        else dict(values)
    )
    return ArmInCell(
        arm_id=arm_id,
        primary_metric_mean=sum(by_query_id.values()) / len(by_query_id),
        p95_latency_ms=p95_latency_ms,
        index_build_seconds=1.0,
        value_by_query_id=by_query_id,
    )


def alternating(high: float, low: float) -> dict[str, float]:
    return {query_id: high if position % 2 else low for position, query_id in enumerate(QUERY_IDS)}


def evidence_of(*arms: ArmInCell, independent_seed_count: int = 200) -> CellEvidence:
    return CellEvidence(
        corpus_id="ait_lds",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=10000,
        metric_name="mrr",
        arms=arms,
        cluster_id_by_query_id={query_id: query_id for query_id in QUERY_IDS},
        independent_seed_count=independent_seed_count,
        minimum_seed_count=150,
    )


def test_an_arm_clear_of_every_other_arm_wins_the_cell() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.9), arm("a2_dense", alternating(0.3, 0.1))), SETTINGS
    )

    assert report.decision.winning_arm_id == "a1_bm25"
    assert report.leader_arm_id == "a1_bm25"
    assert report.runner_up_arm_id == "a2_dense"


def test_arms_the_paired_test_cannot_separate_are_a_tied_set_broken_by_latency() -> None:
    report = report_cell(
        evidence_of(
            arm("a1_bm25", alternating(0.6, 0.5), p95_latency_ms=1.0),
            arm("a4_rerank", alternating(0.5, 0.6), p95_latency_ms=900.0),
        ),
        SETTINGS,
    )

    assert report.decision.winning_arm_id is None
    assert report.decision.tied_arm_ids == ("a1_bm25", "a4_rerank")
    assert report.decision.tie_break is TieBreak.P95_LATENCY


def test_a_control_never_competes_for_the_cell_however_well_it_scores() -> None:
    """C0 is the ceiling and would win every cell it entered; a shortcut is a finding about the
    ground truth, not an architecture to recommend."""
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.6),
            arm("a2_dense", alternating(0.3, 0.1)),
            arm("c0_oracle", 1.0),
            arm("c3_time_proximity", 0.95),
        ),
        SETTINGS,
    )

    assert report.decision.winning_arm_id == "a1_bm25"
    assert {comparison.arm_id for comparison in report.decision.comparisons} == {
        "a1_bm25",
        "a2_dense",
    }


def test_the_oracle_gap_is_the_ceiling_minus_each_arm() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.25), arm("c0_oracle", 1.0)), SETTINGS
    )

    assert report.oracle_gap_by_arm_id == pytest.approx({"a1_bm25": 0.4, "a2_dense": 0.75})


def test_a_shortcut_that_reaches_the_leader_is_flagged() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.2), arm("a2_dense", 0.1), arm("c3_time_proximity", 0.25)),
        SETTINGS,
    )

    assert report.best_shortcut_arm_id == "c3_time_proximity"
    assert report.does_a_shortcut_reach_the_leader


def test_a_shortcut_below_the_leader_is_not_flagged() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.1), arm("c3_same_entity", 0.2)),
        SETTINGS,
    )

    assert not report.does_a_shortcut_reach_the_leader


def test_a_class_the_corpus_cannot_supply_is_underpowered_and_says_by_how_much() -> None:
    report = report_cell(
        evidence_of(
            arm("a1_bm25", alternating(0.6, 0.5)),
            arm("a2_dense", alternating(0.4, 0.45)),
            independent_seed_count=8,
        ),
        SETTINGS,
    )

    assert report.is_underpowered
    assert report.minimum_detectable_difference > 0.0
    assert report.reporting_seed_count == 12
    assert report.reporting_case_count == 12


def test_a_class_at_the_protocol_floor_is_not_underpowered() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.4), independent_seed_count=150),
        SETTINGS,
    )

    assert not report.is_underpowered


def test_a_cell_with_one_retrieval_arm_has_nothing_to_decide_and_says_so() -> None:
    with pytest.raises(InvalidConfigurationError, match="two retrieval arms"):
        report_cell(evidence_of(arm("a1_bm25", 0.6), arm("c0_oracle", 1.0)), SETTINGS)
