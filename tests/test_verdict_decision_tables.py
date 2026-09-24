"""One mode-E cell of the decision tables, decided on each attack case's false negative
(protocol 4.4, 4.6, 4.8).

Every cell below is built by hand: 120 attack cases, one seed each unless a test is about
paraphrases, beside three cases that are not attacks. An arm is written down as the attacks it
missed, so each rate and each decision can be checked on paper.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bakeoff.adapters.query_record import read_query_file
from bakeoff.application.verdict_decision_tables import (
    PRIMARY_RANKING_METRIC_PATH,
    build_verdict_cell_reports,
)
from bakeoff.domain.cell_decisions import TieBreak
from bakeoff.domain.errors import ConfigHashMismatchError, InvalidConfigurationError
from bakeoff.domain.prompts import NO_PROMPT_TEMPLATE_ID
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.significance import SignificanceSettings
from bakeoff.domain.verdict_decision_tables import (
    RecordedVerdictArm,
    RecordedVerdictCell,
    VerdictCellEvidence,
    report_verdict_cell,
)

SETTINGS = SignificanceSettings(
    alpha=0.05,
    bootstrap_resamples=2000,
    bootstrap_seed=20260921,
    minimum_detectable_difference_power=0.80,
)
ATTACK_QUERY_IDS = tuple(f"attack-{index:03d}" for index in range(120))
OTHER_QUERY_IDS = ("benign-0", "benign-1", "null-0")
EVERY_QUERY_ID = ATTACK_QUERY_IDS + OTHER_QUERY_IDS
ONE_SEED_PER_QUERY = {query_id: query_id for query_id in EVERY_QUERY_ID}
GENERATOR = "local-server:qwen3-8b reasoning_effort=none"
PROMPT = "verdict-prompt-v2"


def verdict_arm(
    arm_id: str,
    missed: Collection[str] = (),
    *,
    tokens_per_case: float = 1500.0,
    p95_latency_ms: float = 2000.0,
    generator_model_version: str = GENERATOR,
    prompt_template_id: str = PROMPT,
    attack_query_ids: Collection[str] = ATTACK_QUERY_IDS,
    case_query_ids: Collection[str] = EVERY_QUERY_ID,
) -> RecordedVerdictArm:
    """An arm that missed exactly `missed` among its attacks and escalated every other one."""
    missed_rate = len(missed) / len(attack_query_ids)
    return RecordedVerdictArm(
        arm_id=arm_id,
        generator_model_version=generator_model_version,
        prompt_template_id=prompt_template_id,
        false_negative_rate=missed_rate,
        missed_as_benign_rate=missed_rate,
        false_positive_rate=0.0,
        unreadable_reply_rate=0.0,
        gated_correctness=1.0 - missed_rate,
        tokens_per_case=tokens_per_case,
        p95_latency_ms=p95_latency_ms,
        case_query_ids=frozenset(case_query_ids),
        is_false_negative_by_query_id={
            query_id: query_id in missed for query_id in attack_query_ids
        },
    )


def first_attacks(count: int) -> tuple[str, ...]:
    return ATTACK_QUERY_IDS[:count]


def evidence_of(
    *arms: RecordedVerdictArm,
    cluster_id_by_query_id: Mapping[str, str] = ONE_SEED_PER_QUERY,
    minimum_attack_seed_count: int = 100,
) -> VerdictCellEvidence:
    return VerdictCellEvidence(
        corpus_id="ait_lds",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=1000,
        arms=arms,
        cluster_id_by_query_id=cluster_id_by_query_id,
        minimum_attack_seed_count=minimum_attack_seed_count,
    )


def test_the_arm_that_misses_fewest_attacks_wins_a_cell_with_enough_seeds() -> None:
    # a1_bm25 misses 12 of 120 attacks, a3_hybrid 30 and a2_dense 60, each a superset of the one
    # before, so a1_bm25 escalates 18 and 48 attacks the others miss and misses none they catch:
    # exact McNemar puts both well under Holm's thresholds.
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(12)),
            verdict_arm("a2_dense", first_attacks(60)),
            verdict_arm("a3_hybrid", first_attacks(30)),
        ),
        SETTINGS,
    )

    assert report.decision.winning_arm_id == "a1_bm25"
    assert report.leader_arm_id == "a1_bm25"
    assert report.runner_up_arm_id == "a3_hybrid"
    assert report.false_negative_rate_over_seeds_by_arm_id == pytest.approx(
        {"a1_bm25": 0.1, "a2_dense": 0.5, "a3_hybrid": 0.25}
    )
    behind = report.difference_from_leader("a2_dense")
    assert behind.false_negative_rate_difference == pytest.approx(0.4)
    assert behind.is_significant
    assert not report.is_underpowered
    assert (report.case_count, report.attack_case_count, report.attack_seed_count) == (
        123,
        120,
        120,
    )
    assert report.minimum_detectable_difference is not None


def test_arms_the_paired_test_cannot_separate_are_tied_and_ordered_by_tokens_per_case() -> None:
    # Each misses five attacks the other escalates, so McNemar has nothing to go on. a4_rerank
    # spends fewer tokens and is far slower: tokens break the tie before latency does.
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(10), tokens_per_case=1200.0, p95_latency_ms=10.0),
            verdict_arm(
                "a4_rerank", ATTACK_QUERY_IDS[5:15], tokens_per_case=800.0, p95_latency_ms=5000.0
            ),
        ),
        SETTINGS,
    )

    assert report.decision.winning_arm_id is None
    assert report.decision.tied_arm_ids == ("a4_rerank", "a1_bm25")
    assert report.decision.tie_break is TieBreak.TOKENS_PER_CASE
    assert not report.difference_from_leader("a4_rerank").is_significant


def test_a_control_never_competes_for_the_cell_however_few_attacks_it_misses() -> None:
    """C0 sees the gold events and would win every cell it entered; a shortcut is a finding about
    the ground truth, not an architecture to recommend."""
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(12)),
            verdict_arm("a2_dense", first_attacks(60)),
            verdict_arm("c0_oracle"),
            verdict_arm("c3_time_proximity", first_attacks(6)),
        ),
        SETTINGS,
    )

    assert report.decision.winning_arm_id == "a1_bm25"
    assert report.leader_arm_id == "a1_bm25"
    assert {comparison.arm_id for comparison in report.decision.comparisons} == {
        "a1_bm25",
        "a2_dense",
    }
    assert report.false_negative_rate_over_seeds_by_arm_id["c0_oracle"] == 0.0
    assert report.false_negative_rate_over_seeds_by_arm_id["c3_time_proximity"] == pytest.approx(
        0.05
    )
    with pytest.raises(InvalidConfigurationError, match="c0_oracle"):
        report.difference_from_leader("c0_oracle")


def test_the_oracle_gap_is_how_many_more_attacks_each_arm_lets_through_than_the_oracle() -> None:
    # The oracle misses 0.1, a1_bm25 0.25 and a2_dense 0.5.
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(30)),
            verdict_arm("a2_dense", first_attacks(60)),
            verdict_arm("c0_oracle", first_attacks(12)),
        ),
        SETTINGS,
    )

    assert report.oracle_gap_by_arm_id == pytest.approx({"a1_bm25": 0.15, "a2_dense": 0.4})


def test_a_cell_without_the_oracle_reports_no_gap() -> None:
    report = report_verdict_cell(
        evidence_of(verdict_arm("a1_bm25", first_attacks(30)), verdict_arm("a2_dense")),
        SETTINGS,
    )

    assert report.oracle_gap_by_arm_id == {}


def test_each_attack_seed_counts_once_in_the_rate_the_leader_is_chosen_on() -> None:
    # attack-000 to attack-005 paraphrase one seed; the other 114 attacks are a seed each, 115
    # seeds in all. a1_bm25 misses the six paraphrases, 0.05 over cases but 1/115 over seeds;
    # a2_dense misses three single seeds, 0.025 over cases but 3/115 over seeds. The paired test
    # weighs seeds, so a1_bm25 leads, and its difference is the one the test measured.
    six_paraphrases = {
        query_id: ("seed-0" if query_id in first_attacks(6) else query_id)
        for query_id in EVERY_QUERY_ID
    }
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(6)),
            verdict_arm("a2_dense", ATTACK_QUERY_IDS[6:9]),
            cluster_id_by_query_id=six_paraphrases,
        ),
        SETTINGS,
    )

    assert report.leader_arm_id == "a1_bm25"
    assert report.false_negative_rate_over_seeds_by_arm_id == pytest.approx(
        {"a1_bm25": 1 / 115, "a2_dense": 3 / 115}
    )
    assert report.difference_from_leader("a2_dense").false_negative_rate_difference == (
        pytest.approx(2 / 115)
    )
    assert report.attack_seed_count == 115


def test_the_cell_names_the_arms_generator_even_when_a_control_comes_first() -> None:
    """A controls run passed first to `report verdicts` must not name a detector as generator."""
    detector = verdict_arm(
        "c1_classical",
        ATTACK_QUERY_IDS,
        generator_model_version="c1_classical:random_forest_100_sqrt",
        prompt_template_id=NO_PROMPT_TEMPLATE_ID,
    )

    report = report_verdict_cell(
        evidence_of(detector, verdict_arm("a1_bm25", first_attacks(12)), verdict_arm("a3_hybrid")),
        SETTINGS,
    )

    assert (report.generator_model_version, report.prompt_template_id) == (GENERATOR, PROMPT)


def test_a_control_scored_against_another_attack_set_is_refused() -> None:
    """Same case identifiers, another set of attacks: a label changed between the two runs."""
    relabelled = verdict_arm("c0_oracle", attack_query_ids=ATTACK_QUERY_IDS[:-1])

    with pytest.raises(InvalidConfigurationError, match="counted different cases as attacks"):
        report_verdict_cell(
            evidence_of(
                verdict_arm("a1_bm25", first_attacks(12)), verdict_arm("a3_hybrid"), relabelled
            ),
            SETTINGS,
        )


def test_a_control_that_reads_no_prompt_sits_beside_the_arms_whatever_they_were_put_to() -> None:
    """C1 and C2 decide without a generator, so no generator of theirs can differ from the arms'."""
    detector = verdict_arm(
        "c1_classical",
        ATTACK_QUERY_IDS,
        generator_model_version="c1_classical:random_forest_100_sqrt",
        prompt_template_id=NO_PROMPT_TEMPLATE_ID,
    )

    report = report_verdict_cell(
        evidence_of(verdict_arm("a1_bm25", first_attacks(12)), verdict_arm("a3_hybrid"), detector),
        SETTINGS,
    )

    assert report.false_negative_rate_over_seeds_by_arm_id["c1_classical"] == 1.0
    assert "c1_classical" not in report.decision.tied_arm_ids


@pytest.mark.parametrize(
    ("arm_id", "generator_model_version", "prompt_template_id"),
    [
        ("a2_dense", "local-server:llama-3.1-8b", PROMPT),
        ("a2_dense", GENERATOR, "verdict-prompt-v1"),
        ("c0_oracle", "local-server:llama-3.1-8b", PROMPT),
    ],
)
def test_arms_put_to_another_generator_or_prompt_are_refused(
    arm_id: str, generator_model_version: str, prompt_template_id: str
) -> None:
    """A verdict measures an arm, a model and a prompt together, controls as much as arms."""
    other = verdict_arm(
        arm_id,
        first_attacks(60),
        generator_model_version=generator_model_version,
        prompt_template_id=prompt_template_id,
    )

    with pytest.raises(InvalidConfigurationError, match="different generators or prompts"):
        report_verdict_cell(
            evidence_of(verdict_arm("a1_bm25", first_attacks(12)), verdict_arm("a3_hybrid"), other),
            SETTINGS,
        )


@pytest.mark.parametrize("arm_id", ["a2_dense", "c0_oracle"])
def test_arms_that_answered_different_cases_are_refused(arm_id: str) -> None:
    """Runs drawn with another `--cases-per-cell` hold other cases, and cannot be paired."""
    fewer_cases = [query_id for query_id in EVERY_QUERY_ID if query_id != "benign-1"]

    with pytest.raises(InvalidConfigurationError, match="answered different cases"):
        report_verdict_cell(
            evidence_of(
                verdict_arm("a1_bm25"),
                verdict_arm("a3_hybrid"),
                verdict_arm(arm_id, case_query_ids=fewer_cases),
            ),
            SETTINGS,
        )


def test_a_cell_with_fewer_attack_seeds_than_the_floor_is_underpowered_however_many_cases() -> None:
    # Each seed has two paraphrases, so 120 attack cases, above the floor of 100, are 60 seeds.
    paraphrase_pairs = {query_id: query_id for query_id in OTHER_QUERY_IDS} | {
        query_id: f"seed-{position // 2}" for position, query_id in enumerate(ATTACK_QUERY_IDS)
    }
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(12)),
            verdict_arm("a2_dense", first_attacks(30)),
            cluster_id_by_query_id=paraphrase_pairs,
        ),
        SETTINGS,
    )

    assert report.is_underpowered
    assert (report.attack_case_count, report.attack_seed_count) == (120, 60)
    assert report.minimum_detectable_difference is not None
    assert report.minimum_detectable_difference > 0.0


def test_a_cell_at_the_floor_is_not_underpowered() -> None:
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(12)),
            verdict_arm("a2_dense", first_attacks(30)),
            minimum_attack_seed_count=120,
        ),
        SETTINGS,
    )

    assert not report.is_underpowered


def test_a_single_attack_seed_leaves_the_minimum_detectable_difference_unestimated() -> None:
    """One seed is no spread at all, so no MDD is claimed rather than one computed from nothing."""
    one_attack_seed = {query_id: query_id for query_id in OTHER_QUERY_IDS} | dict.fromkeys(
        ATTACK_QUERY_IDS, "seed-0"
    )
    report = report_verdict_cell(
        evidence_of(
            verdict_arm("a1_bm25", first_attacks(12)),
            verdict_arm("a2_dense", first_attacks(60)),
            cluster_id_by_query_id=one_attack_seed,
        ),
        SETTINGS,
    )

    assert report.attack_seed_count == 1
    assert report.minimum_detectable_difference is None
    assert report.is_underpowered


def test_a_cell_with_one_arm_has_nothing_to_decide_and_says_so() -> None:
    with pytest.raises(InvalidConfigurationError, match="a decision needs two arms"):
        report_verdict_cell(evidence_of(verdict_arm("a1_bm25"), verdict_arm("c0_oracle")), SETTINGS)


def test_a_cell_with_no_attack_is_refused() -> None:
    """No arm could have missed anything, and every false-negative rate would read 0."""
    arms = [
        replace(
            verdict_arm(arm_id),
            case_query_ids=frozenset(OTHER_QUERY_IDS),
            is_false_negative_by_query_id={},
        )
        for arm_id in ("a1_bm25", "a2_dense")
    ]

    with pytest.raises(InvalidConfigurationError, match="no attack case"):
        report_verdict_cell(evidence_of(*arms), SETTINGS)


# ---- cells from more than one run (protocol 4.7) -------------------------------------------------

FIXTURE_CASE_QUERY_IDS = ("PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005")
FIXTURE_ATTACK_QUERY_IDS = ("PL-0001", "PL-0004", "PL-0005")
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


def fixture_arm(arm_id: str, missed: Collection[str] = ()) -> RecordedVerdictArm:
    return verdict_arm(
        arm_id,
        missed,
        attack_query_ids=FIXTURE_ATTACK_QUERY_IDS,
        case_query_ids=FIXTURE_CASE_QUERY_IDS,
    )


def recorded_cell(
    run_id: str, *arms: RecordedVerdictArm, hardware_profile: str = "box"
) -> RecordedVerdictCell:
    return RecordedVerdictCell(
        corpus_id="fixture",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=36,
        arms=arms,
        manifest=replace(MANIFEST, run_id=run_id, hardware_profile=hardware_profile),
    )


@pytest.fixture
def fixture_queries(fixture_root: Path) -> tuple[EvaluationQuery, ...]:
    return read_query_file(fixture_root / "queries" / "fixture_queries.jsonl")


def test_arms_from_two_runs_meet_in_one_cell(
    fixture_queries: tuple[EvaluationQuery, ...], protocol: ProtocolConstants
) -> None:
    """The mode-R arms and A0, A5, A6 are put to the generator by different plans."""
    (report,) = build_verdict_cell_reports(
        [
            recorded_cell("run-0001", fixture_arm("a1_bm25"), fixture_arm("c0_oracle")),
            recorded_cell("run-0002", fixture_arm("a0_long_context", ["PL-0005"])),
        ],
        fixture_queries,
        protocol,
    )

    assert {arm.arm_id for arm in report.evidence.arms} == {
        "a1_bm25",
        "c0_oracle",
        "a0_long_context",
    }
    assert {comparison.arm_id for comparison in report.decision.comparisons} == {
        "a1_bm25",
        "a0_long_context",
    }
    # PL-0001 and its paraphrase PL-0004 are one seed and PL-0005 another.
    assert report.attack_seed_count == 2
    assert report.false_negative_rate_over_seeds_by_arm_id["a0_long_context"] == 0.5


def test_the_floor_is_the_protocols_minimum_of_answerable_malicious_cases(
    fixture_queries: tuple[EvaluationQuery, ...], protocol: ProtocolConstants
) -> None:
    (report,) = build_verdict_cell_reports(
        [recorded_cell("run-0001", fixture_arm("a1_bm25"), fixture_arm("a2_dense"))],
        fixture_queries,
        protocol,
    )

    assert report.evidence.minimum_attack_seed_count == protocol.require_integer(
        "ground_truth.answerable_malicious_cases_minimum"
    )
    assert report.is_underpowered


def test_an_arm_measured_twice_in_one_cell_is_refused(
    fixture_queries: tuple[EvaluationQuery, ...], protocol: ProtocolConstants
) -> None:
    """Two measurements of one arm in one cell would hand the correction an arm against itself."""
    with pytest.raises(InvalidConfigurationError, match="a1_bm25 was measured twice"):
        build_verdict_cell_reports(
            [
                recorded_cell("run-0001", fixture_arm("a1_bm25"), fixture_arm("a2_dense")),
                recorded_cell("run-0002", fixture_arm("a1_bm25", ["PL-0005"])),
            ],
            fixture_queries,
            protocol,
        )


def test_runs_measured_under_different_settings_are_refused_when_they_share_a_cell(
    fixture_queries: tuple[EvaluationQuery, ...], protocol: ProtocolConstants
) -> None:
    with pytest.raises(ConfigHashMismatchError, match="hardware_profile box != laptop"):
        build_verdict_cell_reports(
            [
                recorded_cell("run-0001", fixture_arm("a1_bm25"), fixture_arm("a2_dense")),
                recorded_cell(
                    "run-0002", fixture_arm("a0_long_context"), hardware_profile="laptop"
                ),
            ],
            fixture_queries,
            protocol,
        )


def test_a_protocol_that_ranks_verdicts_on_another_column_is_refused(
    fixture_queries: tuple[EvaluationQuery, ...], protocol: ProtocolConstants
) -> None:
    entry = protocol.require_entry(PRIMARY_RANKING_METRIC_PATH)
    ranked_on_false_alarms = replace(
        protocol,
        entries=dict(protocol.entries)
        | {PRIMARY_RANKING_METRIC_PATH: replace(entry, value="false_positive_rate")},
    )

    with pytest.raises(InvalidConfigurationError, match=PRIMARY_RANKING_METRIC_PATH):
        build_verdict_cell_reports(
            [recorded_cell("run-0001", fixture_arm("a1_bm25"), fixture_arm("a2_dense"))],
            fixture_queries,
            ranked_on_false_alarms,
        )
