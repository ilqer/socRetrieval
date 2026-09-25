"""A threshold on `malicious_probability` learned from the labels: Youden's J over the fitted cases,
cross-fitted by seed so no case is judged by a threshold that saw its label or its paraphrase's."""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import exact_mcnemar_p_value_of_counts
from bakeoff.domain.verdict_step_comparison import VerdictStepArm, VerdictStepCase
from bakeoff.domain.verdict_threshold import (
    MODEL_OWN_THRESHOLD,
    ErrorCounts,
    fit_threshold,
    learn_threshold_of,
    learn_thresholds,
)


def attack(query_id: str, probability: float | None, *, is_caught: bool = False) -> VerdictStepCase:
    return VerdictStepCase(
        query_id=query_id,
        is_attack=True,
        is_verdict_correct=is_caught,
        has_answered=True,
        malicious_probability=probability,
    )


def other(query_id: str, probability: float | None, *, is_raised: bool = False) -> VerdictStepCase:
    return VerdictStepCase(
        query_id=query_id,
        is_attack=False,
        is_verdict_correct=not is_raised,
        has_answered=True,
        malicious_probability=probability,
    )


def arm(
    *cases: VerdictStepCase, run_id: str = "run-0024", rung_size: int = 10000
) -> VerdictStepArm:
    return VerdictStepArm(
        run_id=run_id,
        arm_id="c0_oracle",
        corpus_id="ait_lds",
        query_class=QueryClass.POINT_LOOKUP,
        rung_size=rung_size,
        generator_model_version="local-server:qwen3-8b reasoning_effort=none",
        prompt_template_id="verdict-prompt-v2",
        false_negative_rate=0.5,
        false_positive_rate=0.0,
        unreadable_reply_rate=0.0,
        tokens_per_case=1000.0,
        p95_latency_ms=2000.0,
        cases=cases,
    )


def test_the_threshold_sits_halfway_between_the_two_sides() -> None:
    scored = [(True, 0.3), (True, 0.2), (False, 0.01), (False, 0.0)]

    assert fit_threshold(scored) == pytest.approx(0.105)


def test_among_thresholds_that_separate_equally_well_the_highest_is_taken() -> None:
    # 0.35, 0.5 and 0.75 are candidates; 0.35 and 0.5 both call every attack and no other case.
    scored = [(True, 0.9), (True, 0.6), (False, 0.1)]

    assert fit_threshold(scored) == MODEL_OWN_THRESHOLD


def test_the_model_s_own_one_half_is_kept_when_no_cut_separates_better() -> None:
    scored = [(True, 0.1), (False, 0.2)]

    assert fit_threshold(scored) == MODEL_OWN_THRESHOLD


def test_a_threshold_is_refused_without_both_sides() -> None:
    with pytest.raises(InvalidConfigurationError, match="attacks and other cases"):
        fit_threshold([(True, 0.3), (True, 0.2)])


def test_each_seed_is_judged_by_a_threshold_fitted_on_the_others() -> None:
    row = learn_threshold_of(
        arm(
            attack("a1", 0.02),
            attack("a2", 0.03),
            attack("a3", 0.9, is_caught=True),
            other("b1", 0.0),
            other("b2", 0.001),
        ),
        {},
    )

    assert row.own == ErrorCounts(
        missed_attack_count=2, attack_count=3, false_alarm_count=0, non_attack_count=2
    )
    assert row.learned == ErrorCounts(
        missed_attack_count=0, attack_count=3, false_alarm_count=0, non_attack_count=2
    )
    assert len(row.fitted_thresholds) == 5
    assert row.against_own is not None
    assert (row.against_own.won_seed_count, row.against_own.lost_seed_count) == (2, 0)
    assert row.against_own.p_value == exact_mcnemar_p_value_of_counts(2, 0)


def test_a_seed_s_paraphrases_are_held_out_with_it() -> None:
    # Held out alone, a1 would be judged by a threshold fitted on its paraphrase a1p (0.015) and
    # caught; held out with its seed, the threshold is fitted on a3 against b1 and b2 and is 0.5.
    row = learn_threshold_of(
        arm(
            attack("a1", 0.02),
            attack("a1p", 0.02),
            attack("a3", 0.9, is_caught=True),
            other("b1", 0.0),
            other("b2", 0.01),
        ),
        {"a1": "seed-1", "a1p": "seed-1"},
    )

    assert row.learned is not None
    assert row.learned.missed_attack_count == 2
    assert len(row.fitted_thresholds) == 4


def test_a_case_without_a_probability_keeps_its_outcome_and_a_null_case_is_left_out() -> None:
    null_case = VerdictStepCase(
        query_id="n1",
        is_attack=None,
        is_verdict_correct=None,
        has_answered=False,
        malicious_probability=0.9,
    )
    row = learn_threshold_of(
        arm(
            attack("a1", 0.02),
            attack("a2", 0.03),
            attack("unreadable", None),
            other("b1", 0.0),
            other("b2", 0.001),
            null_case,
        ),
        {},
    )

    assert row.probability_case_count == 4
    assert row.learned == ErrorCounts(
        missed_attack_count=1, attack_count=3, false_alarm_count=0, non_attack_count=2
    )


def test_no_threshold_is_fitted_when_one_side_has_fewer_than_two_seeds() -> None:
    row = learn_threshold_of(
        arm(attack("a1", 0.02), attack("a2", 0.03), other("b1", 0.0), other("b2", None)), {}
    )

    assert row.learned is None
    assert row.against_own is None
    assert row.fitted_thresholds == ()
    assert row.unfitted_reason is not None
    assert "1 other seed" in row.unfitted_reason


def test_rates_are_over_their_own_side_and_absent_without_one() -> None:
    counts = ErrorCounts(
        missed_attack_count=62, attack_count=82, false_alarm_count=0, non_attack_count=0
    )

    assert counts.false_negative_rate == pytest.approx(62 / 82)
    assert counts.false_positive_rate is None


def test_cells_are_kept_apart_and_one_run_s_arm_is_refused_twice_in_a_cell() -> None:
    cases = (attack("a1", 0.02), attack("a2", 0.03), other("b1", 0.0), other("b2", 0.001))

    cells = learn_thresholds([arm(*cases), arm(*cases, rung_size=100000)], {})

    assert [cell.rung_size for cell in cells] == [10000, 100000]
    with pytest.raises(InvalidConfigurationError, match="given twice"):
        learn_thresholds([arm(*cases), arm(*cases)], {})
