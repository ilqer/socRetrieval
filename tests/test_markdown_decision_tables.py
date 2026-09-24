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
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.shortcut_check import RungShortcutCheck, SingleFieldProbe
from bakeoff.domain.significance import SignificanceSettings

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=500,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)
SHORTCUT_CHECK = ShortcutCheckSettings(
    rules=(ShortcutFlagRule("shortcut_check.time_proximity_flag_ratio", flag_ratio=0.9),),
    single_field_accuracy_flag=0.7,
)
QUERY_IDS = tuple(f"q{index:02d}" for index in range(12))
# Two fields probed at the rung: severity gives the label away, user_name knows no more than the
# class balance. q00 to q02 leak the attacker's address, and q00 leaks "and" as well.
RUNG_CHECK = RungShortcutCheck(
    corpus_slice=CorpusSlice("ait_lds", 1000, 20260918, "c6251c63023e", 980),
    single_field_probe=SingleFieldProbe(
        train_share=0.8,
        judged_event_count=196,
        no_field_accuracy=0.872,
        accuracy_by_field_name={"severity": 0.913, "user_name": 0.872},
    ),
    leaked_terms_by_query_id={query_id: () for query_id in QUERY_IDS}
    | {"q00": ("192.168.130.77", "and"), "q01": ("192.168.130.77",), "q02": ("192.168.130.77",)},
)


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


def report_of(
    ours: dict[str, float],
    theirs: dict[str, float],
    alpha: float,
    rung_check: RungShortcutCheck = RUNG_CHECK,
) -> CellReport:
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
            rung_shortcut_check=rung_check,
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


# ---- S3 and S4 (protocol 4.3) -------------------------------------------------------------------


def test_s3_prints_every_field_beside_no_field_and_bolds_the_contaminated_one() -> None:
    report = report_of(alternating(0.9, 0.8), alternating(0.3, 0.1), 0.05)

    markdown = render_decision_tables([report], ["run-0001"], SETTINGS)

    assert "## Shortcut checks on the ground truth" in markdown
    assert "| no field | 0.872 |" in markdown
    assert "| severity | **0.913** |" in markdown
    assert "| user_name | 0.872 |" in markdown
    assert "`shortcut_check.single_field_accuracy_flag` = 0.7" in markdown
    assert "S3: contaminated at this rung: severity 0.913, against 0.872 with no field" in markdown


def test_s4_counts_the_flagged_reporting_cases_of_each_cell() -> None:
    report = report_of(alternating(0.9, 0.8), alternating(0.3, 0.1), 0.05)

    markdown = render_decision_tables([report], ["run-0001"], SETTINGS)

    assert "| POINT_LOOKUP | 3 of 12 |" in markdown
    assert (
        "S4: 3 of 12 reporting cases hold an attack-only token (`192.168.130.77` in 3, `and` in 1)."
        in markdown
    )
    assert "Without them: 9 cases from 9 seeds, led by a1_bm25." in markdown


def test_every_arm_is_shown_with_and_without_the_flagged_cases() -> None:
    # q00 to q02 are flagged: q00 and q02 score 0.8 for a1_bm25 and q01 scores 0.9, so the nine
    # left hold five at 0.9 and four at 0.8 and average 0.856.
    report = report_of(alternating(0.9, 0.8), alternating(0.3, 0.1), 0.05)

    markdown = render_decision_tables([report], ["run-0001"], SETTINGS)

    assert "| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) |" in markdown
    assert "| a1_bm25 | 0.850 | 0.850 | 0.856 | leader |" in markdown


def test_a_cell_where_nothing_leaks_says_so_rather_than_printing_an_empty_stratum() -> None:
    clean = RungShortcutCheck(
        corpus_slice=RUNG_CHECK.corpus_slice,
        single_field_probe=RUNG_CHECK.single_field_probe,
        leaked_terms_by_query_id=dict.fromkeys(QUERY_IDS, ()),
    )
    report = report_of(alternating(0.9, 0.8), alternating(0.3, 0.1), 0.05, rung_check=clean)

    markdown = render_decision_tables([report], ["run-0001"], SETTINGS)

    assert "S4: no reporting case holds an attack-only token." in markdown
    assert "| a1_bm25 | 0.850 | 0.850 | 0.850 | leader |" in markdown
