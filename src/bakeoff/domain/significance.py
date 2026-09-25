"""Paired comparisons between the arms of one cell (protocol `significance.*`).

A difference in a mean is not a finding. These are the tests that decide whether one is: they
compare arms on the same queries, inside one corpus x class x rung cell, and they count
independent seeds rather than paraphrases, because paraphrases of one seed are not independent
observations (protocol `significance.resample_unit`).
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import comb, sqrt
from statistics import NormalDist, stdev

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.statistics import mean, percentile_by_nearest_rank

_PROCEDURES_THIS_MODULE_IMPLEMENTS: Mapping[str, str] = {
    "significance.binary_test": "exact_mcnemar",
    "significance.continuous_test": "paired_bootstrap_of_the_mean_difference",
    "significance.resample_unit": "seed_cluster",
    "significance.multiplicity_correction": "holm_bonferroni_within_cell",
}
"""Not a second declaration of the protocol's values: a statement of which procedures the code
below actually is. The protocol may freeze a different test tomorrow; what it must never do is
freeze one and be scored by another."""

_ROUNDING_BETWEEN_EQUAL_DIFFERENCES = 1e-12
"""How far apart two per-cluster differences may sit and still be the same number. Not a protocol
value but a property of floating point: every metric here is a fraction in [0, 1], so a difference
equal on paper lands within about 2e-16 of its twin, and no two seeds differ by a real amount
anywhere near 1e-12 on any metric this project records."""


@dataclass(frozen=True, slots=True)
class SignificanceSettings:
    """The protocol's `significance.*` numbers, carried as one payload.

    The bootstrap seed is here for the same reason every other seed in this project is written
    down: an interval nobody can reproduce is not a result (ARCHITECTURE.md section 10).
    """

    alpha: float
    bootstrap_resamples: int
    bootstrap_seed: int
    minimum_detectable_difference_power: float

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise InvalidConfigurationError(f"alpha {self.alpha} is outside (0, 1)")
        if not 0.0 < self.minimum_detectable_difference_power < 1.0:
            raise InvalidConfigurationError(
                f"power {self.minimum_detectable_difference_power} is outside (0, 1)"
            )
        if self.bootstrap_resamples < 1:
            raise InvalidConfigurationError("a bootstrap draws at least one resample")

    @classmethod
    def from_protocol(cls, protocol: ProtocolConstants) -> SignificanceSettings:
        """Refuses to run when the protocol names a procedure this module does not implement."""
        for path, implemented in _PROCEDURES_THIS_MODULE_IMPLEMENTS.items():
            frozen = protocol.require_text(path)
            if frozen != implemented:
                raise InvalidConfigurationError(
                    f"{path} is frozen at {frozen}; this module implements {implemented}"
                )
        if not protocol.require_flag("significance.comparisons_are_paired"):
            raise InvalidConfigurationError(
                "significance.comparisons_are_paired is false, and every test here is paired"
            )
        return cls(
            alpha=protocol.require_decimal("significance.alpha"),
            bootstrap_resamples=protocol.require_integer("significance.bootstrap_resamples"),
            bootstrap_seed=protocol.require_integer("significance.bootstrap_seed"),
            minimum_detectable_difference_power=protocol.require_decimal(
                "significance.minimum_detectable_difference_power"
            ),
        )


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """A two-sided interval on the difference between two arms, in the metric's own units."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise InvalidConfigurationError(
                f"interval [{self.lower}, {self.upper}] has its bounds the wrong way round"
            )

    @property
    def excludes_zero(self) -> bool:
        return self.lower > 0.0 or self.upper < 0.0

    @property
    def is_entirely_above_zero(self) -> bool:
        """The arm is ahead, rather than merely different. An interval below zero excludes zero
        just as firmly and means the arm lost."""
        return self.lower > 0.0


class MetricScale(Enum):
    """Which test a metric takes, which is a property of the metric and not of the arm."""

    BINARY = "binary"
    CONTINUOUS = "continuous"


@dataclass(frozen=True, slots=True)
class PerArmMeasurements:
    """One arm's value of one metric for every query in the cell."""

    arm_id: str
    value_by_query_id: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class CellMeasurements:
    """Every arm of one cell, measured on the same queries by the same metric.

    Comparisons are paired (protocol `significance.comparisons_are_paired`), so the arms have to
    carry the identical query set: an arm measured on a different set is not comparable, and
    averaging around the difference would hide it.
    """

    cell_id: str
    metric_name: str
    scale: MetricScale
    cluster_id_by_query_id: Mapping[str, str]
    per_arm: tuple[PerArmMeasurements, ...]

    def __post_init__(self) -> None:
        if len(self.per_arm) < 2:
            raise InvalidConfigurationError(
                f"{self.metric_name}: a comparison needs two arms, got "
                f"{[arm.arm_id for arm in self.per_arm]}"
            )
        arm_ids = [arm.arm_id for arm in self.per_arm]
        repeated = sorted({arm_id for arm_id in arm_ids if arm_ids.count(arm_id) > 1})
        if repeated:
            raise InvalidConfigurationError(
                f"{self.metric_name}: {repeated} appear twice in this cell; one configuration "
                "per arm per cell reaches the table, or the correction counts an arm against "
                "itself as a comparison"
            )
        first, *rest = self.per_arm
        measured = set(first.value_by_query_id)
        for arm in rest:
            unpaired = measured.symmetric_difference(arm.value_by_query_id)
            if unpaired:
                raise InvalidConfigurationError(
                    f"{self.metric_name}: {first.arm_id} and {arm.arm_id} were measured on "
                    f"different queries, so no pairing exists: {sorted(unpaired)}"
                )
        self._require_a_cluster_for_every_query(measured)
        if self.scale is MetricScale.BINARY:
            self._require_outcomes_rather_than_means()

    def _require_a_cluster_for_every_query(self, query_ids: set[str]) -> None:
        unclustered = sorted(query_ids - set(self.cluster_id_by_query_id))
        if unclustered:
            raise InvalidConfigurationError(
                f"{self.metric_name}: no seed cluster for {unclustered}, so the bootstrap cannot "
                "tell an independent seed from a paraphrase of one"
            )

    def _require_outcomes_rather_than_means(self) -> None:
        for arm in self.per_arm:
            for query_id, value in sorted(arm.value_by_query_id.items()):
                if value not in (0.0, 1.0):
                    raise InvalidConfigurationError(
                        f"{self.metric_name} is binary, so {arm.arm_id} on {query_id} is a hit or "
                        f"a miss, not {value}"
                    )

    def measurements_of(self, arm_id: str) -> PerArmMeasurements:
        for arm in self.per_arm:
            if arm.arm_id == arm_id:
                return arm
        raise InvalidConfigurationError(
            f"{arm_id} was not measured in this cell; measured: "
            f"{[arm.arm_id for arm in self.per_arm]}"
        )

    def value_by_cluster_id(self, arm_id: str) -> Mapping[str, float]:
        """One value per seed cluster: a seed and its paraphrases count once, as their mean."""
        return _value_by_cluster_id(
            self.measurements_of(arm_id).value_by_query_id, self.cluster_id_by_query_id
        )


def mean_over_seed_clusters(
    value_by_query_id: Mapping[str, float], cluster_id_by_query_id: Mapping[str, str]
) -> float:
    """An arm's mean as the paired tests weigh it: each seed once, as the mean of its paraphrases.

    A paired test's mean difference is exactly one arm's mean over seed clusters minus the
    other's, so this is the mean a table prints beside that difference. The mean over queries
    counts a seed once per paraphrase, and where clusters differ in size the two can rank arms
    differently.
    """
    if not value_by_query_id:
        raise InvalidConfigurationError(
            "a mean over seed clusters needs queries, and got no queries"
        )
    unclustered = sorted(set(value_by_query_id) - set(cluster_id_by_query_id))
    if unclustered:
        raise InvalidConfigurationError(
            f"no seed cluster for {unclustered}, so their seeds cannot be counted once each"
        )
    return mean(_value_by_cluster_id(value_by_query_id, cluster_id_by_query_id).values())


def _value_by_cluster_id(
    value_by_query_id: Mapping[str, float], cluster_id_by_query_id: Mapping[str, str]
) -> Mapping[str, float]:
    values_by_cluster: dict[str, list[float]] = {}
    for query_id, value in value_by_query_id.items():
        values_by_cluster.setdefault(cluster_id_by_query_id[query_id], []).append(value)
    return {
        cluster_id: sum(values) / len(values)
        for cluster_id, values in sorted(values_by_cluster.items())
    }


def exact_mcnemar_p_value(cell: CellMeasurements, arm_id: str, against_arm_id: str) -> float:
    """Two-sided exact McNemar on the clusters the two arms disagree about.

    The concordant clusters carry no information about which arm is better, which is the whole
    point of the test: with 500 queries both arms answer identically, the twelve they split on are
    the evidence. Exact rather than the chi-squared approximation because that count is small.
    """
    _require_scale(cell, MetricScale.BINARY)
    ours = cell.value_by_cluster_id(arm_id)
    theirs = cell.value_by_cluster_id(against_arm_id)
    won = sum(1 for cluster_id, value in ours.items() if value > theirs[cluster_id])
    lost = sum(1 for cluster_id, value in ours.items() if value < theirs[cluster_id])
    return exact_mcnemar_p_value_of_counts(won, lost)


@dataclass(frozen=True, slots=True)
class SeedsWonAndLost:
    seed_count: int
    won_seed_count: int
    """Seeds where the first side was right more often than the second."""
    lost_seed_count: int


def seeds_won_and_lost(
    outcomes: Sequence[tuple[str, bool, bool]], cluster_id_by_query_id: Mapping[str, str]
) -> SeedsWonAndLost:
    """Each (query id, first side right, second side right), paraphrases averaged into their seed
    first (protocol 4.4), then counted as a win, a loss or a tie for the first side."""
    first_by_cluster: dict[str, list[float]] = {}
    second_by_cluster: dict[str, list[float]] = {}
    for query_id, is_first_right, is_second_right in outcomes:
        cluster_id = cluster_id_by_query_id.get(query_id, query_id)
        first_by_cluster.setdefault(cluster_id, []).append(float(is_first_right))
        second_by_cluster.setdefault(cluster_id, []).append(float(is_second_right))
    won = lost = 0
    for cluster_id, first_values in first_by_cluster.items():
        first_mean = mean(first_values)
        second_mean = mean(second_by_cluster[cluster_id])
        won += first_mean > second_mean
        lost += first_mean < second_mean
    return SeedsWonAndLost(
        seed_count=len(first_by_cluster), won_seed_count=won, lost_seed_count=lost
    )


def exact_mcnemar_p_value_of_counts(won: int, lost: int) -> float:
    """Two-sided exact McNemar from the discordant counts alone: clusters one arm won, and lost."""
    return _two_sided_binomial_p_value(successes=min(won, lost), trials=won + lost)


@dataclass(frozen=True, slots=True)
class PairedTest:
    """Two arms of one cell compared on the same queries, by the test the metric's scale takes.

    A binary metric carries no interval: exact McNemar answers whether the arms differ, not by
    how much (protocol `significance.binary_test`). The decision rule therefore reads
    `is_significant` together with the sign of the difference, which both scales report.
    """

    arm_id: str
    against_arm_id: str
    mean_difference: float
    p_value: float
    confidence_interval: ConfidenceInterval | None = None


def compare_paired_arms(
    cell: CellMeasurements,
    arm_id: str,
    against_arm_id: str,
    settings: SignificanceSettings,
) -> PairedTest:
    """The one place a metric's scale chooses its test, so no caller has to know the difference."""
    difference = mean(_difference_by_cluster_id(cell, arm_id, against_arm_id).values())
    if cell.scale is MetricScale.BINARY:
        return PairedTest(
            arm_id=arm_id,
            against_arm_id=against_arm_id,
            mean_difference=difference,
            p_value=exact_mcnemar_p_value(cell, arm_id, against_arm_id),
        )
    resampled_means = _resampled_mean_differences(cell, arm_id, against_arm_id, settings)
    return PairedTest(
        arm_id=arm_id,
        against_arm_id=against_arm_id,
        mean_difference=difference,
        p_value=_bootstrap_p_value(resampled_means, settings.bootstrap_resamples),
        confidence_interval=ConfidenceInterval(
            lower=percentile_by_nearest_rank(resampled_means, settings.alpha / 2),
            upper=percentile_by_nearest_rank(resampled_means, 1 - settings.alpha / 2),
        ),
    )


def paired_bootstrap_interval(
    cell: CellMeasurements,
    arm_id: str,
    against_arm_id: str,
    settings: SignificanceSettings,
) -> ConfidenceInterval:
    """A percentile interval on the mean difference, resampling whole seed clusters."""
    _require_scale(cell, MetricScale.CONTINUOUS)
    interval = compare_paired_arms(cell, arm_id, against_arm_id, settings).confidence_interval
    if interval is None:  # pragma: no cover - a continuous metric always carries one
        raise InvalidConfigurationError(f"{cell.metric_name} produced no interval")
    return interval


def _resampled_mean_differences(
    cell: CellMeasurements,
    arm_id: str,
    against_arm_id: str,
    settings: SignificanceSettings,
) -> list[float]:
    """Mean differences over `bootstrap_resamples` draws of whole seed clusters, sorted.

    Resampling queries rather than clusters would treat five paraphrases of one seed as five
    independent observations, which narrows the interval by a factor no amount of data justifies
    and turns a tie into a win (protocol `significance.resample_unit`).

    The draw is keyed on the arm pair in sorted order and negated when the caller asked for the
    other direction. Drawing each direction separately would let one arm beat the other and lose
    to it in the same cell, on nothing but which resamples each direction happened to get.
    """
    first, second = sorted((arm_id, against_arm_id))
    difference_by_cluster_id = _difference_by_cluster_id(cell, first, second)
    cluster_ids = sorted(difference_by_cluster_id)
    if not cluster_ids:
        raise InvalidConfigurationError(
            f"{cell.metric_name}: {arm_id} against {against_arm_id} has no queries to resample"
        )

    draw = random.Random(f"{settings.bootstrap_seed}|{cell.metric_name}|{first}|{second}")
    resampled_means = [
        mean(difference_by_cluster_id[cluster_id] for cluster_id in drawn)
        for drawn in (
            draw.choices(cluster_ids, k=len(cluster_ids))
            for _ in range(settings.bootstrap_resamples)
        )
    ]
    if arm_id != first:
        resampled_means = [-difference for difference in resampled_means]
    return sorted(resampled_means)


def _bootstrap_p_value(resampled_means: Sequence[float], resample_count: int) -> float:
    """How often the resamples land on the far side of zero, two-sided.

    The count is offset by one so the p-value can never be reported as zero: ten thousand
    resamples that all agree are evidence of a difference, not proof of one.
    """
    at_or_below = sum(1 for difference in resampled_means if difference <= 0.0)
    at_or_above = sum(1 for difference in resampled_means if difference >= 0.0)
    return min(1.0, 2 * (min(at_or_below, at_or_above) + 1) / (resample_count + 1))


def minimum_detectable_difference(
    cell: CellMeasurements, arm_id: str, against_arm_id: str, settings: SignificanceSettings
) -> float | None:
    """The smallest true difference between two arms that this cell's seeds would detect, or None
    when the cell measured no spread to estimate it from.

    Protocol 4.4: (z at 1 - alpha/2 plus z at the power) times the standard deviation of the
    per-cluster paired differences, over the square root of the cluster count. For a binary metric
    that deviation is sqrt(q - d**2), with q the discordant share and d the mean difference, which
    is 4.4's sqrt(q/n) rule when the arms differ little. It reads the spread this cell measured
    rather than a planning guess, so it says what this cell could have told apart.

    **Identical differences on every seed give None, never 0.** Their sample deviation is 0, and
    an MDD of 0 would claim the cell resolves any difference at all, when it has shown only that
    these seeds did not vary. Flooring the deviation instead was rejected: a continuous metric
    has no smallest non-zero spread to floor it at, so any floor would be a number this cell did
    not measure. Differences within `_ROUNDING_BETWEEN_EQUAL_DIFFERENCES` of each other count as
    identical, or two arms differing by 0.1 on every seed would report a deviation of 6e-17.
    """
    differences = tuple(_difference_by_cluster_id(cell, arm_id, against_arm_id).values())
    if len(differences) < 2:
        raise InvalidConfigurationError(
            f"{cell.metric_name}: a spread needs two seed clusters, and {cell.cell_id} holds "
            f"{len(differences)}"
        )
    if max(differences) - min(differences) <= _ROUNDING_BETWEEN_EQUAL_DIFFERENCES:
        return None
    z_score_at = NormalDist().inv_cdf
    z_sum = z_score_at(1.0 - settings.alpha / 2.0) + z_score_at(
        settings.minimum_detectable_difference_power
    )
    return z_sum * stdev(differences) / sqrt(len(differences))


def holm_bonferroni_significance[Comparison](
    p_value_by_comparison: Mapping[Comparison, float], alpha: float
) -> Mapping[Comparison, bool]:
    """Which of one cell's comparisons survive the correction for making several of them.

    Holm steps down the sorted p-values against a threshold that loosens as comparisons are
    spent, so it keeps comparisons plain Bonferroni would refuse while holding the same
    family-wise error rate. **It stops at the first comparison that fails**: testing each one
    against its own threshold independently would call a weaker comparison significant while
    refusing a stronger one, which is not a correction but a sorting error.

    The family is the arms of one cell, never the configurations an arm tried internally
    (protocol `sweep.reported_configurations_per_arm_per_cell`).
    """
    in_order = sorted(p_value_by_comparison.items(), key=lambda pair: (pair[1], str(pair[0])))
    comparison_count = len(in_order)
    significant: dict[Comparison, bool] = {}
    still_significant = True
    for spent, (comparison, p_value) in enumerate(in_order):
        threshold = alpha / (comparison_count - spent)
        still_significant = still_significant and p_value <= threshold
        significant[comparison] = still_significant
    return significant


def _difference_by_cluster_id(
    cell: CellMeasurements, arm_id: str, against_arm_id: str
) -> Mapping[str, float]:
    ours = cell.value_by_cluster_id(arm_id)
    theirs = cell.value_by_cluster_id(against_arm_id)
    return {cluster_id: value - theirs[cluster_id] for cluster_id, value in ours.items()}


def _two_sided_binomial_p_value(successes: int, trials: int) -> float:
    """Under the null the two arms are equally likely to win a discordant cluster, so the count
    is Binomial(n, 0.5). No disagreement at all is no evidence of a difference."""
    if trials == 0:
        return 1.0
    tail = sum(comb(trials, count) for count in range(successes + 1)) / 2.0**trials
    return min(1.0, 2 * tail)


def _require_scale(cell: CellMeasurements, scale: MetricScale) -> None:
    if cell.scale is not scale:
        raise InvalidConfigurationError(
            f"{cell.metric_name} is {cell.scale.value} and takes the "
            f"{cell.scale.value} test, not the {scale.value} one"
        )
