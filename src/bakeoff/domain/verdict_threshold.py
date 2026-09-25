"""A threshold on `malicious_probability` learned from the labels, in place of the model's own
label (ARCHITECTURE 31).

The model writes its likeliest label, so it says malicious only where it holds malicious likelier
than benign: a threshold of one half. The verdict-step runs rank attacks above the rest (AUROC
0.93-1.0) and still leave most attacks below that half, so the cut, not the ranking, is where they
are lost. This learns the cut from labelled cases and reports what it would have caught, and what
false alarms it would have raised.

**Cross-fitted by seed.** Mode E answers only the reporting split, so no tuning case carries a
probability to learn from. Each seed is judged instead by a threshold fitted on every other seed of
the same variant and cell, its paraphrases held out with it: no case is judged by a threshold that
saw its own label, or the label of a rewording of its question.

**Youden's J picks the threshold**: the true-positive rate less the false-positive rate over the
fitted cases, so no price of a miss against a false alarm is chosen here. A case at or above the
threshold is called malicious.

A case with no probability (an unreadable reply, or a run that did not record one) keeps the
outcome the model gave. A null case is neither an attack nor scored for false positives and is left
out, as the verdict tables leave it. McNemar pairs each case's learned outcome with the model's own,
a miss being a miss as in the verdict tables, paraphrases averaged into their seed first.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import exact_mcnemar_p_value_of_counts, seeds_won_and_lost
from bakeoff.domain.verdict_step_comparison import VerdictStepArm, group_arms_by_cell

MODEL_OWN_THRESHOLD: Final = 0.5
"""Where the model's own label sits: it writes malicious when that is likelier than benign."""

MINIMUM_SEEDS_PER_SIDE: Final = 2
"""With one seed on a side, holding that seed out leaves the side empty and J undefined."""


@dataclass(frozen=True, slots=True)
class ErrorCounts:
    missed_attack_count: int
    attack_count: int
    false_alarm_count: int
    non_attack_count: int

    @property
    def false_negative_rate(self) -> float | None:
        return self.missed_attack_count / self.attack_count if self.attack_count else None

    @property
    def false_positive_rate(self) -> float | None:
        return self.false_alarm_count / self.non_attack_count if self.non_attack_count else None


@dataclass(frozen=True, slots=True)
class PairedAgainstOwn:
    seed_count: int
    won_seed_count: int
    """Seeds the learned threshold got right more often than the model's own label."""
    lost_seed_count: int
    p_value: float


@dataclass(frozen=True, slots=True)
class ThresholdRow:
    arm: VerdictStepArm
    probability_case_count: int
    """Scored cases (attacks and other cases, no null case) that carry a probability."""
    own: ErrorCounts
    learned: ErrorCounts | None
    """None when no threshold could be fitted; `unfitted_reason` says why."""
    fitted_thresholds: tuple[float, ...]
    """One per held-out seed that carries a probability."""
    against_own: PairedAgainstOwn | None
    unfitted_reason: str | None


@dataclass(frozen=True, slots=True)
class ThresholdCell:
    corpus_id: str
    query_class: QueryClass
    rung_size: int
    rows: tuple[ThresholdRow, ...]


@dataclass(frozen=True, slots=True)
class _ScoredCase:
    query_id: str
    seed_id: str
    is_attack: bool
    is_own_correct: bool
    malicious_probability: float | None


def learn_thresholds(
    arms: Sequence[VerdictStepArm], cluster_id_by_query_id: Mapping[str, str]
) -> tuple[ThresholdCell, ...]:
    """Every cell the arms measured, in the order first seen; within a cell, the arms in the order
    given, each with its own threshold."""
    return tuple(
        ThresholdCell(
            corpus_id=cell_arms[0].corpus_id,
            query_class=cell_arms[0].query_class,
            rung_size=cell_arms[0].rung_size,
            rows=tuple(learn_threshold_of(arm, cluster_id_by_query_id) for arm in cell_arms),
        )
        for cell_arms in group_arms_by_cell(arms).values()
    )


def learn_threshold_of(
    arm: VerdictStepArm, cluster_id_by_query_id: Mapping[str, str]
) -> ThresholdRow:
    """The arm's errors under its own label and under a threshold cross-fitted by seed. A query
    missing from `cluster_id_by_query_id` is its own seed."""
    scored = [
        _ScoredCase(
            query_id=case.query_id,
            seed_id=cluster_id_by_query_id.get(case.query_id, case.query_id),
            is_attack=case.is_attack,
            is_own_correct=case.is_verdict_correct,
            malicious_probability=case.malicious_probability,
        )
        for case in arm.cases
        if case.is_attack is not None and case.is_verdict_correct is not None
    ]
    with_probability = [case for case in scored if case.malicious_probability is not None]
    own_correct_by_query_id = {case.query_id: case.is_own_correct for case in scored}
    unfitted_reason = _why_no_threshold_fits(with_probability)
    if unfitted_reason is not None:
        return ThresholdRow(
            arm=arm,
            probability_case_count=len(with_probability),
            own=_count_errors(scored, own_correct_by_query_id),
            learned=None,
            fitted_thresholds=(),
            against_own=None,
            unfitted_reason=unfitted_reason,
        )
    learned_correct_by_query_id = dict(own_correct_by_query_id)
    fitted_thresholds: list[float] = []
    for seed_id in sorted({case.seed_id for case in with_probability}):
        threshold = fit_threshold(
            [
                (case.is_attack, _probability_of(case))
                for case in with_probability
                if case.seed_id != seed_id
            ]
        )
        fitted_thresholds.append(threshold)
        for case in with_probability:
            if case.seed_id == seed_id:
                is_called_malicious = _probability_of(case) >= threshold
                learned_correct_by_query_id[case.query_id] = is_called_malicious == case.is_attack
    seeds = seeds_won_and_lost(
        [
            (case.query_id, learned_correct_by_query_id[case.query_id], case.is_own_correct)
            for case in scored
        ],
        {case.query_id: case.seed_id for case in scored},
    )
    return ThresholdRow(
        arm=arm,
        probability_case_count=len(with_probability),
        own=_count_errors(scored, own_correct_by_query_id),
        learned=_count_errors(scored, learned_correct_by_query_id),
        fitted_thresholds=tuple(fitted_thresholds),
        against_own=PairedAgainstOwn(
            seed_count=seeds.seed_count,
            won_seed_count=seeds.won_seed_count,
            lost_seed_count=seeds.lost_seed_count,
            p_value=exact_mcnemar_p_value_of_counts(seeds.won_seed_count, seeds.lost_seed_count),
        ),
        unfitted_reason=None,
    )


def fit_threshold(scored: Sequence[tuple[bool, float]]) -> float:
    """The probability at or above which a case is called malicious that maximises Youden's J over
    `scored` (is attack, probability). Candidates are the model's own one half and every point
    halfway between two adjacent probabilities; among equal J the highest, so a tie raises fewer
    alarms. Refused unless both attacks and other cases are given, since J needs both."""
    attack_probabilities = sorted(probability for is_attack, probability in scored if is_attack)
    other_probabilities = sorted(probability for is_attack, probability in scored if not is_attack)
    if not attack_probabilities or not other_probabilities:
        raise InvalidConfigurationError(
            "a threshold needs attacks and other cases to separate; "
            f"{len(attack_probabilities)} attacks and {len(other_probabilities)} other cases given"
        )
    distinct = sorted({probability for _, probability in scored})
    candidates = {MODEL_OWN_THRESHOLD, *((low + high) / 2 for low, high in pairwise(distinct))}
    return max(
        candidates,
        key=lambda threshold: (
            _share_at_or_above(attack_probabilities, threshold)
            - _share_at_or_above(other_probabilities, threshold),
            threshold,
        ),
    )


def _share_at_or_above(sorted_probabilities: Sequence[float], threshold: float) -> float:
    at_or_above = len(sorted_probabilities) - bisect_left(sorted_probabilities, threshold)
    return at_or_above / len(sorted_probabilities)


def _why_no_threshold_fits(with_probability: Sequence[_ScoredCase]) -> str | None:
    attack_seed_count = len({case.seed_id for case in with_probability if case.is_attack})
    other_seed_count = len({case.seed_id for case in with_probability if not case.is_attack})
    if min(attack_seed_count, other_seed_count) >= MINIMUM_SEEDS_PER_SIDE:
        return None
    return (
        f"{attack_seed_count} attack seed(s) and {other_seed_count} other seed(s) carry a "
        f"probability; each side needs {MINIMUM_SEEDS_PER_SIDE}, so one is left to fit on when a "
        "seed is held out"
    )


def _probability_of(case: _ScoredCase) -> float:
    if case.malicious_probability is None:
        raise InvalidConfigurationError(f"{case.query_id} carries no probability to threshold")
    return case.malicious_probability


def _count_errors(
    scored: Sequence[_ScoredCase], is_correct_by_query_id: Mapping[str, bool]
) -> ErrorCounts:
    attacks = [case for case in scored if case.is_attack]
    others = [case for case in scored if not case.is_attack]
    return ErrorCounts(
        missed_attack_count=sum(not is_correct_by_query_id[case.query_id] for case in attacks),
        attack_count=len(attacks),
        false_alarm_count=sum(not is_correct_by_query_id[case.query_id] for case in others),
        non_attack_count=len(others),
    )
