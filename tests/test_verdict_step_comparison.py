"""The verdict step compared across runs: AUROC of `malicious_probability`, McNemar against a
baseline on the cases both answered, counted by seed, and the cells kept apart."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import exact_mcnemar_p_value_of_counts
from bakeoff.domain.verdict_step_comparison import (
    VerdictStepArm,
    VerdictStepCase,
    compare_verdict_steps,
    malicious_probability_auroc,
    pair_against_baseline,
)


def case(
    query_id: str,
    *,
    is_attack: bool | None = True,
    is_correct: bool | None = True,
    has_answered: bool = True,
    probability: float | None = None,
) -> VerdictStepCase:
    return VerdictStepCase(
        query_id=query_id,
        is_attack=is_attack,
        is_verdict_correct=is_correct,
        has_answered=has_answered,
        malicious_probability=probability,
    )


def arm(run_id: str, *cases: VerdictStepCase, rung_size: int = 1000) -> VerdictStepArm:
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


def test_auroc_is_one_when_every_attack_outranks_every_other_case() -> None:
    cases = [
        case("a", probability=0.9),
        case("b", probability=0.6),
        case("c", is_attack=False, probability=0.5),
        case("d", is_attack=False, probability=0.1),
    ]

    assert malicious_probability_auroc(cases) == 1.0


def test_auroc_counts_a_tie_as_half_and_skips_cases_without_a_probability_or_a_side() -> None:
    cases = [
        case("a", probability=0.5),
        case("b", is_attack=False, probability=0.5),
        case("c", probability=None),
        case("d", is_attack=None, is_correct=None, probability=0.0),
    ]

    assert malicious_probability_auroc(cases) == 0.5


def test_auroc_is_not_available_with_attacks_only_or_no_probabilities() -> None:
    assert malicious_probability_auroc([case("a", probability=0.9)]) is None
    assert malicious_probability_auroc([case("a"), case("b", is_attack=False)]) is None


def test_mcnemar_pairs_only_the_cases_both_answered() -> None:
    baseline = arm(
        "run-24",
        case("PL-1", is_correct=False),
        case("PL-2", is_correct=False),
        case("PL-3", is_correct=False, has_answered=False),
    )
    variant = arm(
        "run-25",
        case("PL-1", is_correct=True),
        case("PL-2", is_correct=True),
        case("PL-3", is_correct=True),
    )

    paired = pair_against_baseline(variant, baseline, {})

    assert paired.both_answered_case_count == 2
    assert (paired.won_seed_count, paired.lost_seed_count) == (2, 0)
    assert paired.p_value == exact_mcnemar_p_value_of_counts(2, 0) == 0.5


def test_paraphrases_of_one_seed_count_once() -> None:
    baseline = arm("run-24", case("PL-1", is_correct=False), case("PL-4", is_correct=False))
    variant = arm("run-25", case("PL-1", is_correct=True), case("PL-4", is_correct=True))

    paired = pair_against_baseline(variant, baseline, {"PL-1": "PL-1", "PL-4": "PL-1"})

    assert paired.seed_count == 1
    assert (paired.won_seed_count, paired.lost_seed_count) == (1, 0)


def test_a_variant_with_fewer_cases_is_paired_on_the_cases_it_shares() -> None:
    baseline = arm("run-24", *(case(f"PL-{index}") for index in range(10)))
    thinking = arm("run-30", *(case(f"PL-{index}", is_correct=False) for index in range(4)))

    paired = pair_against_baseline(thinking, baseline, {})

    assert paired.both_answered_case_count == 4
    assert paired.lost_seed_count == 4


def test_each_cell_gets_its_own_baseline_the_first_arm_unless_one_is_named() -> None:
    first = arm("run-24", case("PL-1"))
    second = arm("run-25", case("PL-1", is_correct=False))
    other_rung = arm("run-25", case("PL-1"), rung_size=10000)
    other_rung = replace(other_rung, arm_id="c1_classical")

    cells = compare_verdict_steps([first, second, other_rung], {})

    assert [cell.rung_size for cell in cells] == [1000, 10000]
    assert cells[0].baseline_key == "run-24:c0_oracle"
    assert cells[0].rows[0].against_baseline is None
    assert cells[0].rows[1].against_baseline is not None
    assert cells[1].baseline_key == "run-25:c1_classical"

    named = compare_verdict_steps([first, second, other_rung], {}, "run-25:c0_oracle")

    assert named[0].baseline_key == "run-25:c0_oracle"
    assert named[1].baseline_key is None
    assert all(row.against_baseline is None for row in named[1].rows)


def test_the_same_run_and_arm_twice_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="twice"):
        compare_verdict_steps([arm("run-24"), arm("run-24")], {})


def test_one_run_measuring_two_cells_is_one_variant_in_each() -> None:
    cells = compare_verdict_steps(
        [
            arm("run-24", rung_size=10000),
            replace(arm("run-24", rung_size=10000), query_class=QueryClass.PRECEDENT),
        ],
        {},
    )

    assert [cell.query_class for cell in cells] == [QueryClass.POINT_LOOKUP, QueryClass.PRECEDENT]
    assert [cell.baseline_key for cell in cells] == ["run-24:c0_oracle", "run-24:c0_oracle"]
