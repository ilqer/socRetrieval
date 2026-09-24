"""The decision tables as Markdown: what the page says has to be what the protocol and the cell say.

Tests after, on the adapter: each builds one cell by hand, decides it with the domain, and reads
the lines a reader would.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.adapters.markdown_decision_tables import render_decision_tables
from bakeoff.domain.decision_tables import (
    ArmInCell,
    CellEvidence,
    CellReport,
    ShortcutCheckSettings,
    ShortcutFlagRule,
    report_cell,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import SignificanceSettings

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=500,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)
SHORTCUT_CHECK = ShortcutCheckSettings(
    rules=(ShortcutFlagRule("shortcut_check.time_proximity_flag_ratio", flag_ratio=0.9),)
)
QUERY_IDS = tuple(f"q{index:02d}" for index in range(12))


def arm(arm_id: str, value_by_query_id: dict[str, float]) -> ArmInCell:
    mean_over_queries = sum(value_by_query_id.values()) / len(value_by_query_id)
    return ArmInCell(
        arm_id=arm_id,
        primary_metric_mean_over_queries=mean_over_queries,
        recall_at_10_mean=mean_over_queries,
        p95_latency_ms=10.0,
        index_build_seconds=1.0,
        value_by_query_id=value_by_query_id,
    )


def report_of(ours: dict[str, float], theirs: dict[str, float], alpha: float) -> CellReport:
    return report_cell(
        CellEvidence(
            corpus_id="ait_lds",
            query_class=QueryClass.POINT_LOOKUP,
            rung_size=1000,
            metric_name="mrr",
            arms=(arm("a1_bm25", ours), arm("a2_dense", theirs)),
            cluster_id_by_query_id={query_id: query_id for query_id in QUERY_IDS},
            independent_seed_count=12,
            minimum_seed_count=150,
        ),
        replace(SETTINGS, alpha=alpha),
        SHORTCUT_CHECK,
    )


def alternating(high: float, low: float) -> dict[str, float]:
    return {query_id: high if position % 2 else low for position, query_id in enumerate(QUERY_IDS)}


@pytest.mark.parametrize(("alpha", "header"), [(0.05, "[95% CI]"), (0.01, "[99% CI]")])
def test_the_interval_level_in_the_header_is_one_minus_the_protocols_alpha(
    alpha: float, header: str
) -> None:
    settings = replace(SETTINGS, alpha=alpha)
    report = report_of(alternating(0.9, 0.8), alternating(0.3, 0.1), alpha)

    markdown = render_decision_tables([report], ["run-0001"], settings)

    assert f"| Δ vs leader {header} |" in markdown


def test_a_minimum_detectable_difference_below_the_printed_precision_is_not_printed_as_zero() -> (
    None
):
    # The arms differ by 0.10000 or 0.10001 on alternate seeds: a real spread (sample SD about
    # 5.2e-6), so an MDD of about 2.8 x 5.2e-6 / sqrt(12) = 4.2e-6, which three places print as 0.
    report = report_of(alternating(0.60001, 0.6), alternating(0.5, 0.5), 0.05)

    markdown = render_decision_tables([report], ["run-0001"], SETTINGS)

    assert report.minimum_detectable_difference is not None
    assert "MDD for a1_bm25 against a2_dense: < 0.001." in markdown
    assert "Underpowered: minimum detectable difference < 0.001.**" in markdown
    assert "0.000." not in markdown
