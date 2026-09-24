"""The verdict step compared with itself: one arm's evidence put to other prompts, models or
reasoning settings, one run each.

`verdict_decision_tables` decides a cell between retrieval arms put to one generator with one
prompt, so it refuses exactly this comparison: here the evidence is held constant (C0's gold
events) and the verdict step is what varies. Nothing is decided. Each variant is reported with its
rates and costs, how well its `malicious_probability` separates attacks from the rest (AUROC), and
an exact McNemar against a baseline variant.

**McNemar counts seeds, on the cases both variants answered.** A case either variant abstained on
or could not be read back is left out of the pair, so the test is on what each variant said, not
on how often it said something; the unreadable rate reports that part. A case counts as correct
when an attack came back malicious or a case that is not an attack did not, and paraphrases of one
seed are averaged into one cluster before the two variants are compared, as protocol 4.4 counts
them. Variants with fewer cases (thinking on runs 40 a cell) are paired on the cases they share.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import exact_mcnemar_p_value_of_counts


@dataclass(frozen=True, slots=True)
class VerdictStepCase:
    """What one variant did with one case, as far as this comparison reads it."""

    query_id: str
    is_attack: bool | None
    """None for a case that is neither an attack nor scored for false positives (a null case)."""
    is_verdict_correct: bool | None
    has_answered: bool
    """A readable reply that did not abstain."""
    malicious_probability: float | None


@dataclass(frozen=True, slots=True)
class VerdictStepArm:
    """One arm of one run's cell: one variant of the verdict step."""

    run_id: str
    arm_id: str
    corpus_id: str
    query_class: QueryClass
    rung_size: int
    generator_model_version: str
    prompt_template_id: str
    false_negative_rate: float
    false_positive_rate: float
    unreadable_reply_rate: float
    tokens_per_case: float
    p95_latency_ms: float
    cases: tuple[VerdictStepCase, ...]

    @property
    def key(self) -> str:
        return f"{self.run_id}:{self.arm_id}"

    @property
    def cell_id(self) -> tuple[str, QueryClass, int]:
        return (self.corpus_id, self.query_class, self.rung_size)


@dataclass(frozen=True, slots=True)
class PairedAgainstBaseline:
    both_answered_case_count: int
    seed_count: int
    won_seed_count: int
    """Seeds where this variant was right more often than the baseline."""
    lost_seed_count: int
    p_value: float


@dataclass(frozen=True, slots=True)
class VerdictStepRow:
    arm: VerdictStepArm
    auroc: float | None
    """None when no case carries a probability, or only one side (attack or not) does."""
    auroc_case_count: int
    against_baseline: PairedAgainstBaseline | None
    """None for the baseline itself."""


@dataclass(frozen=True, slots=True)
class VerdictStepCell:
    corpus_id: str
    query_class: QueryClass
    rung_size: int
    baseline_key: str | None
    """None when the named baseline did not measure this cell; then nothing is paired."""
    rows: tuple[VerdictStepRow, ...]


def compare_verdict_steps(
    arms: Sequence[VerdictStepArm],
    cluster_id_by_query_id: Mapping[str, str],
    baseline_key: str | None = None,
) -> tuple[VerdictStepCell, ...]:
    """Every cell the arms measured, in the order first seen; within a cell, the arms in the order
    given. The baseline is the arm named `run_id:arm_id`, or else the cell's first arm."""
    # A run measures several cells with one arm, so a variant is one run's arm in one cell.
    keys = [(arm.key, arm.cell_id) for arm in arms]
    if len(set(keys)) != len(keys):
        raise InvalidConfigurationError(
            "the same run and arm is given twice for one cell; each variant must be one run's "
            "arm, once"
        )
    arms_by_cell: dict[tuple[str, QueryClass, int], list[VerdictStepArm]] = {}
    for arm in arms:
        arms_by_cell.setdefault(arm.cell_id, []).append(arm)
    return tuple(
        _cell(cell_arms, cluster_id_by_query_id, baseline_key)
        for cell_arms in arms_by_cell.values()
    )


def _cell(
    cell_arms: Sequence[VerdictStepArm],
    cluster_id_by_query_id: Mapping[str, str],
    baseline_key: str | None,
) -> VerdictStepCell:
    first = cell_arms[0]
    baseline = next((arm for arm in cell_arms if arm.key == (baseline_key or first.key)), None)
    return VerdictStepCell(
        corpus_id=first.corpus_id,
        query_class=first.query_class,
        rung_size=first.rung_size,
        baseline_key=baseline.key if baseline is not None else None,
        rows=tuple(
            VerdictStepRow(
                arm=arm,
                auroc=malicious_probability_auroc(arm.cases),
                auroc_case_count=len(_scored_cases(arm.cases)),
                against_baseline=(
                    None
                    if baseline is None or arm is baseline
                    else pair_against_baseline(arm, baseline, cluster_id_by_query_id)
                ),
            )
            for arm in cell_arms
        ),
    )


def malicious_probability_auroc(cases: Sequence[VerdictStepCase]) -> float | None:
    """The chance an attack drawn at random is given a higher probability than a case that is not
    an attack, ties counting half (the Mann-Whitney form of the area under the ROC curve)."""
    scored = _scored_cases(cases)
    attacks = [probability for is_attack, probability in scored if is_attack]
    others = [probability for is_attack, probability in scored if not is_attack]
    if not attacks or not others:
        return None
    wins = sum(
        1.0 if attack > other else 0.5 if attack == other else 0.0
        for attack in attacks
        for other in others
    )
    return wins / (len(attacks) * len(others))


def _scored_cases(cases: Sequence[VerdictStepCase]) -> list[tuple[bool, float]]:
    return [
        (case.is_attack, case.malicious_probability)
        for case in cases
        if case.is_attack is not None and case.malicious_probability is not None
    ]


def pair_against_baseline(
    arm: VerdictStepArm, baseline: VerdictStepArm, cluster_id_by_query_id: Mapping[str, str]
) -> PairedAgainstBaseline:
    ours = _answered_correctness_by_query_id(arm)
    theirs = _answered_correctness_by_query_id(baseline)
    shared = sorted(set(ours) & set(theirs))
    ours_by_cluster: dict[str, list[float]] = {}
    theirs_by_cluster: dict[str, list[float]] = {}
    for query_id in shared:
        cluster_id = cluster_id_by_query_id.get(query_id, query_id)
        ours_by_cluster.setdefault(cluster_id, []).append(float(ours[query_id]))
        theirs_by_cluster.setdefault(cluster_id, []).append(float(theirs[query_id]))
    won = lost = 0
    for cluster_id, values in ours_by_cluster.items():
        our_mean = sum(values) / len(values)
        their_values = theirs_by_cluster[cluster_id]
        their_mean = sum(their_values) / len(their_values)
        won += our_mean > their_mean
        lost += our_mean < their_mean
    return PairedAgainstBaseline(
        both_answered_case_count=len(shared),
        seed_count=len(ours_by_cluster),
        won_seed_count=won,
        lost_seed_count=lost,
        p_value=exact_mcnemar_p_value_of_counts(won, lost),
    )


def _answered_correctness_by_query_id(arm: VerdictStepArm) -> dict[str, bool]:
    return {
        case.query_id: case.is_verdict_correct
        for case in arm.cases
        if case.has_answered and case.is_verdict_correct is not None
    }
