"""One cell of the Phase 4 tables, decided from what each query scored (protocol 4.3 to 4.8).

Every cell below is built by hand so the arithmetic can be checked on paper: twelve queries, each
arm's value per query written out, and the decision the paired tests must reach.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from bakeoff.adapters.shortcut_arms import SAME_ENTITY_ARM_ID, TIME_PROXIMITY_ARM_ID
from bakeoff.domain.cell_decisions import TieBreak
from bakeoff.domain.decision_tables import (
    FLAGGED_QUERIES_ARE_DELETED_PATH,
    ArmInCell,
    CellEvidence,
    RecordedArm,
    RecordedCell,
    ShortcutCheckSettings,
    ShortcutFlagRule,
    report_cell,
    require_poolable_runs,
    without_queries,
)
from bakeoff.domain.errors import ConfigHashMismatchError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.shortcut_check import RungShortcutCheck, SingleFieldProbe
from bakeoff.domain.significance import SignificanceSettings

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=2000,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)
SHORTCUT_CHECK = ShortcutCheckSettings(
    rules=(
        ShortcutFlagRule(protocol_path="shortcut_check.time_proximity_flag_ratio", flag_ratio=0.9),
        ShortcutFlagRule(protocol_path="shortcut_check.same_entity_flag_ratio", flag_ratio=0.9),
    ),
    single_field_accuracy_flag=0.7,
)
QUERY_IDS = tuple(f"q{index:02d}" for index in range(12))
ONE_SEED_PER_QUERY = {query_id: query_id for query_id in QUERY_IDS}


def rung_check_leaking(
    leaked_terms_by_query_id: Mapping[str, tuple[str, ...]] | None = None,
    accuracy_by_field_name: Mapping[str, float] | None = None,
) -> RungShortcutCheck:
    """S3 and S4 at the cell's rung: every query read, and none leaking unless a test says so."""
    return RungShortcutCheck(
        corpus_slice=CorpusSlice("ait_lds", 10000, 20260918, "c6251c63023e", 9961),
        single_field_probe=SingleFieldProbe(
            train_share=0.8,
            judged_event_count=1993,
            no_field_accuracy=0.657,
            accuracy_by_field_name=accuracy_by_field_name or {"host_name": 0.814},
        ),
        leaked_terms_by_query_id={query_id: () for query_id in QUERY_IDS}
        | dict(leaked_terms_by_query_id or {}),
    )


def arm(
    arm_id: str,
    values: Mapping[str, float] | float,
    p95_latency_ms: float = 10.0,
    recall_at_10: float | None = None,
) -> ArmInCell:
    """An arm whose Recall@10 is its primary mean unless a test is about the shortcut check."""
    by_query_id = (
        {query_id: float(values) for query_id in QUERY_IDS}
        if isinstance(values, int | float)
        else dict(values)
    )
    mean_over_queries = sum(by_query_id.values()) / len(by_query_id)
    return ArmInCell(
        arm_id=arm_id,
        primary_metric_mean_over_queries=mean_over_queries,
        recall_at_10_mean=mean_over_queries if recall_at_10 is None else recall_at_10,
        p95_latency_ms=p95_latency_ms,
        index_build_seconds=1.0,
        value_by_query_id=by_query_id,
    )


def alternating(high: float, low: float) -> dict[str, float]:
    return {query_id: high if position % 2 else low for position, query_id in enumerate(QUERY_IDS)}


def evidence_of(
    *arms: ArmInCell,
    independent_seed_count: int = 200,
    cluster_id_by_query_id: Mapping[str, str] = ONE_SEED_PER_QUERY,
    rung_shortcut_check: RungShortcutCheck | None = None,
) -> CellEvidence:
    return CellEvidence(
        corpus_id="ait_lds",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=10000,
        metric_name="mrr",
        arms=arms,
        cluster_id_by_query_id=cluster_id_by_query_id,
        independent_seed_count=independent_seed_count,
        minimum_seed_count=150,
        rung_shortcut_check=rung_shortcut_check or rung_check_leaking(),
    )


def test_an_arm_clear_of_every_other_arm_wins_the_cell() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.9), arm("a2_dense", alternating(0.3, 0.1))),
        SETTINGS,
        SHORTCUT_CHECK,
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
        SHORTCUT_CHECK,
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
        SHORTCUT_CHECK,
    )

    assert report.decision.winning_arm_id == "a1_bm25"
    assert {comparison.arm_id for comparison in report.decision.comparisons} == {
        "a1_bm25",
        "a2_dense",
    }


def test_the_oracle_gap_is_the_ceiling_minus_each_arm() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.25), arm("c0_oracle", 1.0)),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.oracle_gap_by_arm_id == pytest.approx({"a1_bm25": 0.4, "a2_dense": 0.75})


def test_a_control_measured_on_other_queries_than_the_arms_is_refused() -> None:
    """Its mean and its oracle gap would then be answers to different questions."""
    fewer_queries = {query_id: 1.0 for query_id in QUERY_IDS[:-1]}

    with pytest.raises(InvalidConfigurationError, match="c0_oracle"):
        report_cell(
            evidence_of(
                arm("a1_bm25", 0.6), arm("a2_dense", 0.25), arm("c0_oracle", fewer_queries)
            ),
            SETTINGS,
            SHORTCUT_CHECK,
        )


# ---- leader, means and differences on one weighting (protocol 4.4, 4.6) -------------------------

# One seed with six paraphrases (q00 to q05) and six seeds of one query each (q06 to q11).
SIX_PARAPHRASES_AND_SIX_SINGLE_SEEDS = {
    query_id: ("s0" if position < 6 else query_id) for position, query_id in enumerate(QUERY_IDS)
}


def test_the_leader_and_every_mean_are_weighed_by_seed_as_the_paired_tests_are() -> None:
    # a1_bm25 scores 1.0 on the six paraphrases and 0.0 elsewhere; a2_dense 0.0 on them and 0.4
    # elsewhere. Over queries a1_bm25 leads, 6/12 = 0.5 against 2.4/12 = 0.2. Over the seven
    # seeds a2_dense leads, 2.4/7 = 0.343 against 1/7 = 0.143, and that is the weighting the paired
    # test uses: per-seed differences +1 on s0 and -0.4 on six seeds, mean (1 - 2.4)/7 = -0.2.
    # Leading on the query mean would print a leader that the other arm is ahead of by +0.2.
    six_paraphrases_found = {
        query_id: 1.0 if position < 6 else 0.0 for position, query_id in enumerate(QUERY_IDS)
    }
    single_seeds_found = {
        query_id: 0.0 if position < 6 else 0.4 for position, query_id in enumerate(QUERY_IDS)
    }

    report = report_cell(
        evidence_of(
            arm("a1_bm25", six_paraphrases_found),
            arm("a2_dense", single_seeds_found),
            arm("c0_oracle", 1.0),
            cluster_id_by_query_id=SIX_PARAPHRASES_AND_SIX_SINGLE_SEEDS,
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.leader_arm_id == "a2_dense"
    assert report.mean_over_seeds_by_arm_id == pytest.approx(
        {"a1_bm25": 1 / 7, "a2_dense": 2.4 / 7, "c0_oracle": 1.0}
    )
    against_leader = next(
        comparison
        for comparison in report.decision.comparisons
        if comparison.arm_id == "a1_bm25" and comparison.against_arm_id == "a2_dense"
    )
    assert against_leader.mean_difference == pytest.approx(-0.2)
    assert against_leader.mean_difference == pytest.approx(
        report.mean_over_seeds_by_arm_id["a1_bm25"] - report.mean_over_seeds_by_arm_id["a2_dense"]
    )
    # The oracle gap reads the same means: 1 - 1/7 = 6/7 and 1 - 2.4/7 = 4.6/7.
    assert report.oracle_gap_by_arm_id == pytest.approx({"a1_bm25": 6 / 7, "a2_dense": 4.6 / 7})
    assert report.reporting_case_count == 12
    assert report.reporting_seed_count == 7


# ---- the shortcut check (protocol 4.3 S1 and S2) -------------------------------------------------


def test_a_shortcut_at_the_flag_ratio_of_the_best_arms_recall_flags_the_class() -> None:
    # The best retrieval arm's Recall@10 is 0.8, so a shortcut flags at 0.9 x 0.8 = 0.72 and
    # c3_time_proximity is exactly there. Its mrr (0.1) is far below the leader's: the rule reads
    # Recall@10, not the class's primary metric.
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.6, recall_at_10=0.8),
            arm("a2_dense", alternating(0.3, 0.1), recall_at_10=0.5),
            arm("c3_time_proximity", 0.1, recall_at_10=0.72),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.is_shortcut_solvable
    (check,) = report.shortcut_checks
    assert check.shortcut_arm_id == "c3_time_proximity"
    assert check.best_arm_id == "a1_bm25"
    assert check.flag_threshold == pytest.approx(0.72)
    assert check.rule.protocol_path == "shortcut_check.time_proximity_flag_ratio"
    assert check.flags_the_class


def test_a_shortcut_below_the_flag_ratio_does_not_flag_the_class() -> None:
    # 0.71 < 0.9 x 0.8 = 0.72.
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.6, recall_at_10=0.8),
            arm("a2_dense", 0.1, recall_at_10=0.5),
            arm("c3_same_entity", 0.2, recall_at_10=0.71),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert not report.is_shortcut_solvable
    assert [check.shortcut_arm_id for check in report.shortcut_checks] == ["c3_same_entity"]


def test_a_shortcut_above_the_leader_on_the_primary_metric_alone_does_not_flag_the_class() -> None:
    # mrr 0.95 against the leader's 0.6, but Recall@10 0.1 against a flag threshold of 0.72.
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.6, recall_at_10=0.8),
            arm("a2_dense", 0.1, recall_at_10=0.5),
            arm("c3_time_proximity", 0.95, recall_at_10=0.1),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert not report.is_shortcut_solvable


def test_a_shortcut_is_measured_against_the_best_arm_on_recall_not_the_leader() -> None:
    # a1_bm25 leads on mrr with Recall@10 0.5; a2_dense trails on mrr with Recall@10 0.9. Against
    # the leader a shortcut at 0.6 would clear 0.9 x 0.5 = 0.45; against the best arm it must clear
    # 0.9 x 0.9 = 0.81, and does not.
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.9, recall_at_10=0.5),
            arm("a2_dense", alternating(0.3, 0.1), recall_at_10=0.9),
            arm("c3_time_proximity", 0.1, recall_at_10=0.6),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    (check,) = report.shortcut_checks
    assert report.leader_arm_id == "a1_bm25"
    assert check.best_arm_id == "a2_dense"
    assert check.flag_threshold == pytest.approx(0.81)
    assert not check.flags_the_class


def test_each_shortcut_is_flagged_by_its_own_ratio() -> None:
    # Best Recall@10 0.8. Both shortcuts reach 0.5: time proximity flags at 0.9 x 0.8 = 0.72 and
    # does not; same entity, under a ratio of 0.5, flags at 0.5 x 0.8 = 0.4 and does.
    ratios = replace(
        SHORTCUT_CHECK,
        rules=(
            ShortcutFlagRule("shortcut_check.time_proximity_flag_ratio", flag_ratio=0.9),
            ShortcutFlagRule("shortcut_check.same_entity_flag_ratio", flag_ratio=0.5),
        ),
    )
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.6, recall_at_10=0.8),
            arm("a2_dense", 0.1, recall_at_10=0.5),
            arm("c3_same_entity", 0.2, recall_at_10=0.5),
            arm("c3_time_proximity", 0.2, recall_at_10=0.5),
        ),
        SETTINGS,
        ratios,
    )

    assert [(check.shortcut_arm_id, check.flags_the_class) for check in report.shortcut_checks] == [
        ("c3_same_entity", True),
        ("c3_time_proximity", False),
    ]


def test_a_shortcut_that_found_nothing_does_not_flag_a_class_no_arm_found_anything_in() -> None:
    """0 is 90% of 0, but a shortcut that found nothing has solved nothing."""
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.6, recall_at_10=0.0),
            arm("a2_dense", 0.1, recall_at_10=0.0),
            arm("c3_time_proximity", 0.0, recall_at_10=0.0),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert not report.is_shortcut_solvable


def test_a_shortcut_the_protocol_gives_no_flag_ratio_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="c3_same_session"):
        report_cell(
            evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.1), arm("c3_same_session", 0.2)),
            SETTINGS,
            SHORTCUT_CHECK,
        )


def test_the_flag_ratios_are_read_from_the_protocol_one_per_shortcut(
    protocol: ProtocolConstants,
) -> None:
    """Each `shortcut_check.<name>_flag_ratio` names a shortcut arm the registry actually builds."""
    rules = ShortcutCheckSettings.from_protocol(protocol).rules

    assert {rule.shortcut_arm_id for rule in rules} == {TIME_PROXIMITY_ARM_ID, SAME_ENTITY_ARM_ID}
    for rule in rules:
        assert rule.flag_ratio == pytest.approx(protocol.require_decimal(rule.protocol_path))


# ---- S3 and S4, the checks on the ground truth (protocol 4.3) ------------------------------------


def test_the_single_field_flag_is_read_from_the_protocol(protocol: ProtocolConstants) -> None:
    settings = ShortcutCheckSettings.from_protocol(protocol)

    assert settings.single_field_accuracy_flag == protocol.require_decimal(
        "shortcut_check.single_field_accuracy_flag"
    )


def test_a_protocol_that_deletes_flagged_queries_is_refused(protocol: ProtocolConstants) -> None:
    """These tables keep the flagged cases; deleting them would change what every heading means."""
    entry = protocol.require_entry(FLAGGED_QUERIES_ARE_DELETED_PATH)
    deleting = replace(
        protocol,
        entries=dict(protocol.entries)
        | {FLAGGED_QUERIES_ARE_DELETED_PATH: replace(entry, value=True)},
    )

    with pytest.raises(InvalidConfigurationError, match="with and without"):
        ShortcutCheckSettings.from_protocol(deleting)


def test_a_field_above_the_flag_and_above_no_field_is_contaminated_at_the_cells_rung() -> None:
    # No field scores 0.657; host_name clears both it and the 0.7 flag, user_name clears neither.
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.9),
            arm("a2_dense", 0.1),
            rung_shortcut_check=rung_check_leaking(
                accuracy_by_field_name={"host_name": 0.814, "user_name": 0.657}
            ),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.single_field_check.contaminated_field_names == ("host_name",)


# a1_bm25 leads on every query; a2_dense leads only on the four whose text leaks a term.
LEAKING_QUERY_IDS = QUERY_IDS[:4]
LEAKED = {query_id: ("203.0.113.44",) for query_id in LEAKING_QUERY_IDS}
AHEAD_ON_THE_LEAK = {
    query_id: 1.0 if query_id in LEAKING_QUERY_IDS else 0.2 for query_id in QUERY_IDS
}


def test_s4_sets_the_leaking_cases_aside_and_reports_every_arm_without_them() -> None:
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.5),
            arm("a2_dense", AHEAD_ON_THE_LEAK),
            arm("c0_oracle", 1.0),
            rung_shortcut_check=rung_check_leaking(LEAKED),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    stratum = report.attack_only_token_stratum
    assert stratum.flagged_terms_by_query_id == LEAKED
    assert stratum.flagged_case_count == 4
    assert stratum.unflagged_case_count == 8
    assert stratum.unflagged_seed_count == 8
    assert stratum.unflagged_mean_over_seeds_by_arm_id == pytest.approx(
        {"a1_bm25": 0.5, "a2_dense": 0.2, "c0_oracle": 1.0}
    )


def test_a_lead_the_leaked_terms_decided_changes_hands_without_them() -> None:
    # With the leaking cases a2_dense averages (4 x 1.0 + 8 x 0.2) / 12 = 0.467 against a1_bm25's
    # 0.4; without them it averages 0.2.
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.4),
            arm("a2_dense", AHEAD_ON_THE_LEAK),
            rung_shortcut_check=rung_check_leaking(LEAKED),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.leader_arm_id == "a2_dense"
    assert report.attack_only_token_stratum.unflagged_leader_arm_id == "a1_bm25"


def test_the_flagged_cases_stay_in_the_cell_and_its_decision() -> None:
    """`shortcut_check.flagged_queries_are_deleted` is false: the stratum is beside, not instead."""
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.4),
            arm("a2_dense", AHEAD_ON_THE_LEAK),
            rung_shortcut_check=rung_check_leaking(LEAKED),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.reporting_case_count == 12
    assert report.mean_over_seeds_by_arm_id["a2_dense"] == pytest.approx((4 * 1.0 + 8 * 0.2) / 12)


def test_a_cell_whose_every_case_leaks_has_nothing_to_report_without_them() -> None:
    report = report_cell(
        evidence_of(
            arm("a1_bm25", 0.5),
            arm("a2_dense", 0.2),
            rung_shortcut_check=rung_check_leaking(dict.fromkeys(QUERY_IDS, ("and",))),
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    stratum = report.attack_only_token_stratum
    assert stratum.flagged_case_count == 12
    assert stratum.unflagged_leader_arm_id is None
    assert stratum.unflagged_mean_over_seeds_by_arm_id == {}


def test_a_reporting_case_the_shortcut_check_never_read_is_refused() -> None:
    """Unread is not the same as clean: counting it clean would report a leak as absent."""
    unread = rung_check_leaking()
    unread = replace(
        unread,
        leaked_terms_by_query_id={
            query_id: terms
            for query_id, terms in unread.leaked_terms_by_query_id.items()
            if query_id != "q03"
        },
    )

    with pytest.raises(InvalidConfigurationError, match=r"never read \['q03'\]"):
        report_cell(
            evidence_of(arm("a1_bm25", 0.5), arm("a2_dense", 0.2), rung_shortcut_check=unread),
            SETTINGS,
            SHORTCUT_CHECK,
        )


# ---- power (protocol 4.4) ------------------------------------------------------------------------


def test_a_class_the_corpus_cannot_supply_is_underpowered_and_says_by_how_much() -> None:
    report = report_cell(
        evidence_of(
            arm("a1_bm25", alternating(0.6, 0.5)),
            arm("a2_dense", alternating(0.4, 0.45)),
            independent_seed_count=8,
        ),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.is_underpowered
    assert report.minimum_detectable_difference is not None
    assert report.minimum_detectable_difference > 0.0
    assert report.reporting_seed_count == 12
    assert report.reporting_case_count == 12


def test_leading_arms_that_never_differ_leave_the_minimum_detectable_difference_unestimated() -> (
    None
):
    """Identical on every seed, so no spread was measured and none is claimed."""
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.6), independent_seed_count=8),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert report.minimum_detectable_difference is None


def test_a_class_at_the_protocol_floor_is_not_underpowered() -> None:
    report = report_cell(
        evidence_of(arm("a1_bm25", 0.6), arm("a2_dense", 0.4), independent_seed_count=150),
        SETTINGS,
        SHORTCUT_CHECK,
    )

    assert not report.is_underpowered


def test_a_cell_with_one_retrieval_arm_has_nothing_to_decide_and_says_so() -> None:
    with pytest.raises(InvalidConfigurationError, match="two retrieval arms"):
        report_cell(
            evidence_of(arm("a1_bm25", 0.6), arm("c0_oracle", 1.0)), SETTINGS, SHORTCUT_CHECK
        )


# ---- which runs may share a cell (protocol 4.7, ARCHITECTURE section 10) -------------------------

MANIFEST = RunManifest(
    run_id="run-0001",
    config_hash="abc123",
    protocol_version="1.0.0",
    corpus_manifest_hash="def456",
    code_revision="0.1.0",
    lockfile_hash="789abc",
    hardware_profile="box",
    started_at_utc=datetime(2026, 9, 24, 9, 0, tzinfo=UTC),
    swept_configuration_count_by_arm_id={"a1_bm25": 56},
)


def test_runs_that_held_the_same_settings_constant_may_share_a_cell() -> None:
    """A later start, another arm's sweep and another run name are not held-constant settings."""
    later = replace(
        MANIFEST,
        run_id="run-0002",
        started_at_utc=datetime(2026, 9, 25, 9, 0, tzinfo=UTC),
        swept_configuration_count_by_arm_id={"a2_dense": 12},
    )

    require_poolable_runs("ait_lds/POINT_LOOKUP/1000", MANIFEST, later)


def test_runs_that_differ_in_a_held_constant_setting_are_refused_by_name() -> None:
    other_box = replace(
        MANIFEST, run_id="run-0002", config_hash="fff000", hardware_profile="laptop"
    )

    with pytest.raises(ConfigHashMismatchError) as refused:
        require_poolable_runs("ait_lds/POINT_LOOKUP/1000", MANIFEST, other_box)

    message = str(refused.value)
    assert "ait_lds/POINT_LOOKUP/1000" in message
    assert "run-0001" in message
    assert "run-0002" in message
    assert "config_hash abc123 != fff000" in message
    assert "hardware_profile box != laptop" in message
    assert "lockfile_hash" not in message


def test_a_cell_without_some_queries_takes_each_mean_again_over_the_rest() -> None:
    cell = RecordedCell(
        corpus_id="fixture",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=36,
        arms=(
            RecordedArm(
                arm_id="a1_bm25",
                mean_by_metric_name={"mrr": 0.5, "recall_at_10": 0.5},
                p95_latency_ms=4.0,
                index_build_seconds=0.5,
                value_by_query_id_by_metric_name={
                    "mrr": {"PL-1": 1.0, "PL-2": 0.0},
                    "recall_at_10": {"PL-1": 1.0, "PL-2": 0.0},
                },
            ),
        ),
        manifest=MANIFEST,
    )

    (arm,) = without_queries(cell, {"PL-2"}).arms

    assert arm.mean_by_metric_name == {"mrr": 1.0, "recall_at_10": 1.0}
    assert arm.value_by_query_id_by_metric_name["mrr"] == {"PL-1": 1.0}
    assert (arm.p95_latency_ms, arm.index_build_seconds) == (4.0, 0.5)


def test_a_mean_with_no_values_left_to_take_again_is_refused_not_kept() -> None:
    cell = RecordedCell(
        corpus_id="fixture",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=36,
        arms=(
            RecordedArm(
                arm_id="a1_bm25",
                mean_by_metric_name={"mrr": 0.5, "recall_at_10": 0.5},
                p95_latency_ms=4.0,
                index_build_seconds=0.5,
                value_by_query_id_by_metric_name={"mrr": {"PL-1": 1.0, "PL-2": 0.0}},
            ),
        ),
        manifest=MANIFEST,
    )

    with pytest.raises(InvalidConfigurationError, match="recall_at_10"):
        without_queries(cell, {"PL-2"})
    with pytest.raises(InvalidConfigurationError, match="every query"):
        without_queries(
            replace(cell, arms=(replace(cell.arms[0], mean_by_metric_name={"mrr": 0.5}),)),
            {"PL-1", "PL-2"},
        )
