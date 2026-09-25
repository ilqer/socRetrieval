"""One cell of the Phase 4 tables: its decision, and how much the cell could have told apart.

Protocol 4.8: one table per corpus x class x rung, never pooled, and a decision table whose cell
is a winner or a tied set with its tie-break reason. Protocol 4.4: a cell whose class the corpus
cannot supply is reported as underpowered with its minimum detectable difference, never padded.

Only retrieval arms compete for a cell. The controls sit beside them as what they are: C0 is the
ceiling, so it would win every cell it entered, and a C3 shortcut that comes close to the best arm
is a fact about the ground truth rather than a recommendation (BUILD-PLAN phase 3). So are C3's
two checks on the ground truth, S3 and S4, which every cell carries beside its arms.

Every mean a cell reports is taken over seed clusters, each seed once, because that is what the
paired tests weigh: a leader chosen on the mean over queries can trail another arm on the
difference printed beside it whenever a seed carries more paraphrases than its neighbours.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from math import isclose

from bakeoff.domain.cell_decisions import ArmCost, CellDecision, decide_cell
from bakeoff.domain.errors import ConfigHashMismatchError, InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.shortcut_check import (
    SINGLE_FIELD_ACCURACY_PATH,
    RungShortcutCheck,
    SingleFieldCheck,
)
from bakeoff.domain.significance import (
    CellMeasurements,
    MetricScale,
    PerArmMeasurements,
    SignificanceSettings,
    mean_over_seed_clusters,
    minimum_detectable_difference,
)

_BINARY_METRIC_PREFIXES = ("hit_at_", "all_steps_found_at_")
"""A hit, or a whole chain found, is a yes or a no per query, and takes exact McNemar; every other
mode-R metric is a fraction per query and takes the paired bootstrap (protocol 4.6)."""

SHORTCUT_CHECK_METRIC_NAME = "recall_at_10"
"""Protocol 4.3 S1 and S2 flag a class on Recall@10 against the best arm's Recall@10, whatever the
class's primary metric: the check asks whether the gold events can be found without retrieving,
not how well the class's own ranking metric orders them."""

_ORACLE_ARM_PREFIX = "c0_"
_SHORTCUT_ARM_PREFIX = "c3_"
_FLAG_RATIO_PATH_PREFIX = "shortcut_check."
_FLAG_RATIO_PATH_SUFFIX = "_flag_ratio"
FLAGGED_QUERIES_ARE_DELETED_PATH = "shortcut_check.flagged_queries_are_deleted"

HELD_CONSTANT_MANIFEST_FIELD_NAMES = (
    "config_hash",
    "protocol_version",
    "corpus_manifest_hash",
    "lockfile_hash",
    "hardware_profile",
)
"""What two runs must share for their arms to meet in one cell (protocol 4.7, ARCHITECTURE.md
section 10: runs with different hashes are never pooled). The config hash is the rule; the
protocol version sits outside it and is compared beside it. The corpus manifest, lockfile and
hardware profile are inside the hash already and are named again so that a refusal says what
moved, not only that a digest did. The run name, start time, code revision and sweep extents are
not settings the arms were measured under, so they may differ."""


@dataclass(frozen=True, slots=True)
class RecordedArm:
    """One arm of one cell as a run recorded it: the means, the costs, and each query's values."""

    arm_id: str
    mean_by_metric_name: Mapping[str, float]
    p95_latency_ms: float
    index_build_seconds: float
    value_by_query_id_by_metric_name: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class RecordedCell:
    """One cell of one run, with the manifest of the run that measured it."""

    corpus_id: str
    query_class: QueryClass
    rung_size: int
    arms: tuple[RecordedArm, ...]
    manifest: RunManifest

    @property
    def cell_id(self) -> str:
        return f"{self.corpus_id}/{self.query_class.value}/{self.rung_size}"


def without_queries(cell: RecordedCell, excluded_query_ids: Collection[str]) -> RecordedCell:
    """The cell as if the excluded queries had not been asked: each metric's per-query values
    without them, and its mean taken again over what is left. A recorded mean is the mean of its
    per-query values, so nothing else moves; latency and build time stay as measured."""
    excluded = frozenset(excluded_query_ids)

    def kept(arm: RecordedArm) -> RecordedArm:
        value_by_query_id_by_metric_name = {
            name: {
                query_id: value
                for query_id, value in value_by_query_id.items()
                if query_id not in excluded
            }
            for name, value_by_query_id in arm.value_by_query_id_by_metric_name.items()
        }
        mean_by_metric_name = {
            name: _mean_again(cell, arm.arm_id, name, value_by_query_id_by_metric_name.get(name))
            for name in arm.mean_by_metric_name
        }
        return replace(
            arm,
            mean_by_metric_name=mean_by_metric_name,
            value_by_query_id_by_metric_name=value_by_query_id_by_metric_name,
        )

    return replace(cell, arms=tuple(kept(arm) for arm in cell.arms))


def _mean_again(
    cell: RecordedCell, arm_id: str, metric_name: str, value_by_query_id: Mapping[str, float] | None
) -> float:
    """Keeping the recorded mean would count the excluded queries after all, so it is refused."""
    if value_by_query_id is None:
        raise InvalidConfigurationError(
            f"{cell.cell_id}/{arm_id} records {metric_name} with no per-query values, so its mean "
            "cannot be taken again without the excluded queries"
        )
    if not value_by_query_id:
        raise InvalidConfigurationError(
            f"{cell.cell_id}/{arm_id}: every query of {metric_name} is excluded, nothing is left"
        )
    return sum(value_by_query_id.values()) / len(value_by_query_id)


@dataclass(frozen=True, slots=True)
class ArmInCell:
    """One arm's line of a cell, on the cell's primary metric."""

    arm_id: str
    primary_metric_mean_over_queries: float
    """As the results table holds it: every query once, so a seed counts once per paraphrase."""
    recall_at_10_mean: float
    """As the results table holds it: what the shortcut check compares on (protocol 4.3)."""
    p95_latency_ms: float
    index_build_seconds: float
    value_by_query_id: Mapping[str, float]

    @property
    def is_control(self) -> bool:
        return is_control_arm_id(self.arm_id)

    @property
    def is_oracle(self) -> bool:
        return is_oracle_arm_id(self.arm_id)

    @property
    def is_shortcut(self) -> bool:
        return self.arm_id.startswith(_SHORTCUT_ARM_PREFIX)


@dataclass(frozen=True, slots=True)
class CellEvidence:
    """Everything one cell's report is decided from."""

    corpus_id: str
    query_class: QueryClass
    rung_size: int
    metric_name: str
    arms: tuple[ArmInCell, ...]
    cluster_id_by_query_id: Mapping[str, str]
    independent_seed_count: int
    """Seed clusters of the class usable at this rung, on both sides of the split."""
    minimum_seed_count: int
    """The protocol's floor for the class, before any command line lowered it for validation."""
    rung_shortcut_check: RungShortcutCheck
    """S3 and S4 at this cell's rung, taken on the ground truth before any arm ran."""

    @property
    def cell_id(self) -> str:
        return f"{self.corpus_id}/{self.query_class.value}/{self.rung_size}"


@dataclass(frozen=True, slots=True)
class ShortcutFlagRule:
    """One C3 shortcut's flag ratio, read from `shortcut_check.<name>_flag_ratio`, which is the
    rule for the arm `c3_<name>`: the protocol path and the arm share one name."""

    protocol_path: str
    flag_ratio: float

    @property
    def shortcut_arm_id(self) -> str:
        name = self.protocol_path.removeprefix(_FLAG_RATIO_PATH_PREFIX).removesuffix(
            _FLAG_RATIO_PATH_SUFFIX
        )
        return f"{_SHORTCUT_ARM_PREFIX}{name}"


@dataclass(frozen=True, slots=True)
class ShortcutCheckSettings:
    """The protocol's rules for C3 (protocol 4.3, `shortcut_check.*`): the S1 and S2 flag ratios,
    and the S3 accuracy flag. S4 sets no threshold; its flagged cases are set aside, not judged."""

    rules: tuple[ShortcutFlagRule, ...]
    single_field_accuracy_flag: float

    @classmethod
    def from_protocol(cls, protocol: ProtocolConstants) -> ShortcutCheckSettings:
        """Every `shortcut_check.<name>_flag_ratio` the protocol freezes, so a shortcut added to
        the protocol and the arm registry needs no list here as well.

        Refuses a protocol that deletes flagged queries. These tables keep them and report every
        cell with and without them; tables with them deleted would say something else under the
        same headings.
        """
        if protocol.require_flag(FLAGGED_QUERIES_ARE_DELETED_PATH):
            raise InvalidConfigurationError(
                f"{FLAGGED_QUERIES_ARE_DELETED_PATH} is true; these tables keep flagged queries "
                "and report every cell with and without them, which is the only reading written "
                "here"
            )
        return cls(
            rules=tuple(
                ShortcutFlagRule(protocol_path=path, flag_ratio=protocol.require_decimal(path))
                for path in sorted(protocol.entries)
                if path.startswith(_FLAG_RATIO_PATH_PREFIX)
                and path.endswith(_FLAG_RATIO_PATH_SUFFIX)
            ),
            single_field_accuracy_flag=protocol.require_decimal(SINGLE_FIELD_ACCURACY_PATH),
        )

    def rule_for(self, shortcut_arm_id: str) -> ShortcutFlagRule:
        for rule in self.rules:
            if rule.shortcut_arm_id == shortcut_arm_id:
                return rule
        raise InvalidConfigurationError(
            f"{shortcut_arm_id} is a shortcut, and the protocol freezes no "
            f"{_FLAG_RATIO_PATH_PREFIX}*{_FLAG_RATIO_PATH_SUFFIX} for it; the ones it freezes are "
            f"for {[rule.shortcut_arm_id for rule in self.rules]}"
        )


@dataclass(frozen=True, slots=True)
class ShortcutCheck:
    """One C3 shortcut against the best retrieval arm on Recall@10 (protocol 4.3 S1, S2)."""

    rule: ShortcutFlagRule
    shortcut_recall_at_10: float
    best_arm_id: str
    best_arm_recall_at_10: float

    @property
    def shortcut_arm_id(self) -> str:
        return self.rule.shortcut_arm_id

    @property
    def flag_threshold(self) -> float:
        return self.rule.flag_ratio * self.best_arm_recall_at_10

    @property
    def flags_the_class(self) -> bool:
        """At or above its ratio of the best arm's Recall@10, having found something.

        A shortcut that found nothing solves nothing, even where no arm found anything either and
        0 is technically 90% of 0. The comparison forgives rounding, since 0.9 x 0.8 is
        0.7200000000000001 in floating point and a shortcut at 0.72 has reached it.
        """
        if self.shortcut_recall_at_10 <= 0.0:
            return False
        return self.shortcut_recall_at_10 >= self.flag_threshold or isclose(
            self.shortcut_recall_at_10, self.flag_threshold
        )


@dataclass(frozen=True, slots=True)
class AttackOnlyTokenStratum:
    """S4 in one cell (protocol 4.3): the reporting cases whose text holds an attack-only token,
    and every arm once they are set aside.

    The flagged cases stay in the cell and in its decision; this is the "without" the protocol
    reports beside them (`shortcut_check.flagged_queries_are_deleted`). A leader that changes here
    is a ranking the leaked terms decided.
    """

    flagged_terms_by_query_id: Mapping[str, tuple[str, ...]]
    """The flagged reporting cases only, each with the terms that flagged it."""
    unflagged_mean_over_seeds_by_arm_id: Mapping[str, float]
    """Every arm on the cases left, each seed once; empty when every case was flagged."""
    unflagged_case_count: int
    unflagged_seed_count: int
    unflagged_leader_arm_id: str | None

    @property
    def flagged_case_count(self) -> int:
        return len(self.flagged_terms_by_query_id)


@dataclass(frozen=True, slots=True)
class CellReport:
    evidence: CellEvidence
    decision: CellDecision
    mean_over_seeds_by_arm_id: Mapping[str, float]
    """Every arm's primary metric, controls included, each seed counted once: the weighting the
    paired tests use, so a difference in the table is the difference of two means in it."""
    leader_arm_id: str
    runner_up_arm_id: str
    minimum_detectable_difference: float | None
    """For the leader against the runner-up: the one difference this cell most needs to resolve.
    None when their per-seed differences have no spread to estimate it from."""
    reporting_case_count: int
    reporting_seed_count: int
    oracle_gap_by_arm_id: Mapping[str, float]
    shortcut_checks: tuple[ShortcutCheck, ...]
    single_field_check: SingleFieldCheck
    attack_only_token_stratum: AttackOnlyTokenStratum

    @property
    def is_underpowered(self) -> bool:
        return self.evidence.independent_seed_count < self.evidence.minimum_seed_count

    @property
    def is_shortcut_solvable(self) -> bool:
        return any(check.flags_the_class for check in self.shortcut_checks)


def is_control_arm_id(arm_id: str) -> bool:
    """C0 to C3 are controls and A0 to A6 are arms (ARCHITECTURE section 1): controls sit beside a
    cell's decision and never compete in it, in mode R and mode E alike."""
    return arm_id.startswith("c")


def is_oracle_arm_id(arm_id: str) -> bool:
    return arm_id.startswith(_ORACLE_ARM_PREFIX)


def metric_scale_of(metric_name: str) -> MetricScale:
    if metric_name.startswith(_BINARY_METRIC_PREFIXES):
        return MetricScale.BINARY
    return MetricScale.CONTINUOUS


def report_cell(
    evidence: CellEvidence,
    settings: SignificanceSettings,
    shortcut_check_settings: ShortcutCheckSettings,
) -> CellReport:
    """The cell's decision among its retrieval arms, with its power and its controls beside it."""
    retrieval_arms = tuple(arm for arm in evidence.arms if not arm.is_control)
    if len(retrieval_arms) < 2:
        raise InvalidConfigurationError(
            f"{evidence.cell_id} holds {[arm.arm_id for arm in retrieval_arms]}; a decision needs "
            "two retrieval arms"
        )
    _require_controls_on_the_arms_queries(evidence, retrieval_arms)
    measurements = CellMeasurements(
        cell_id=evidence.cell_id,
        metric_name=evidence.metric_name,
        scale=metric_scale_of(evidence.metric_name),
        cluster_id_by_query_id=evidence.cluster_id_by_query_id,
        per_arm=tuple(
            PerArmMeasurements(arm_id=arm.arm_id, value_by_query_id=arm.value_by_query_id)
            for arm in retrieval_arms
        ),
    )
    decision = decide_cell(
        measurements,
        [ArmCost(arm_id=arm.arm_id, p95_latency_ms=arm.p95_latency_ms) for arm in retrieval_arms],
        settings,
    )
    mean_over_seeds_by_arm_id = {
        arm.arm_id: mean_over_seed_clusters(arm.value_by_query_id, evidence.cluster_id_by_query_id)
        for arm in evidence.arms
    }
    leader, runner_up = sorted(
        retrieval_arms, key=lambda arm: (-mean_over_seeds_by_arm_id[arm.arm_id], arm.arm_id)
    )[:2]
    reporting_query_ids = frozenset(leader.value_by_query_id)
    return CellReport(
        evidence=evidence,
        decision=decision,
        mean_over_seeds_by_arm_id=mean_over_seeds_by_arm_id,
        leader_arm_id=leader.arm_id,
        runner_up_arm_id=runner_up.arm_id,
        minimum_detectable_difference=minimum_detectable_difference(
            measurements, leader.arm_id, runner_up.arm_id, settings
        ),
        reporting_case_count=len(reporting_query_ids),
        reporting_seed_count=len(
            {evidence.cluster_id_by_query_id[query_id] for query_id in reporting_query_ids}
        ),
        oracle_gap_by_arm_id=_oracle_gap_by_arm_id(
            evidence.arms, retrieval_arms, mean_over_seeds_by_arm_id
        ),
        shortcut_checks=_shortcut_checks(evidence.arms, retrieval_arms, shortcut_check_settings),
        single_field_check=SingleFieldCheck(
            probe=evidence.rung_shortcut_check.single_field_probe,
            accuracy_flag=shortcut_check_settings.single_field_accuracy_flag,
        ),
        attack_only_token_stratum=_attack_only_token_stratum(
            evidence, retrieval_arms, reporting_query_ids
        ),
    )


def require_poolable_runs(cell_id: str, first: RunManifest, second: RunManifest) -> None:
    """Refuses to put arms from two runs into one cell unless the runs held the same settings
    constant (`HELD_CONSTANT_MANIFEST_FIELD_NAMES`), naming each setting that moved.

    The rule is per cell. Runs that cover disjoint cells may differ, because no comparison is ever
    made across cells (protocol 4.8 never pools across classes, rungs or corpora): a 1k cell
    measured on one box and a 10k cell measured on another put no two arms side by side.
    """
    differences = [
        f"{name} {getattr(first, name)} != {getattr(second, name)}"
        for name in HELD_CONSTANT_MANIFEST_FIELD_NAMES
        if getattr(first, name) != getattr(second, name)
    ]
    if differences:
        raise ConfigHashMismatchError(
            f"{cell_id} would pair arms from {first.run_id} and {second.run_id}, which were "
            f"measured under different settings: {'; '.join(differences)}. Runs with different "
            "held-constant settings are never pooled; report this cell from one of them"
        )


def _require_controls_on_the_arms_queries(
    evidence: CellEvidence, retrieval_arms: tuple[ArmInCell, ...]
) -> None:
    """A control's mean and its oracle gap sit beside the arms' only if they answer the same
    queries; the paired tests check the retrieval arms against each other, and this checks the
    controls against them."""
    measured = set(retrieval_arms[0].value_by_query_id)
    for control in (arm for arm in evidence.arms if arm.is_control):
        unpaired = measured.symmetric_difference(control.value_by_query_id)
        if unpaired:
            raise InvalidConfigurationError(
                f"{evidence.cell_id}: {control.arm_id} was measured on other queries than "
                f"{retrieval_arms[0].arm_id}, so its mean would answer different questions: "
                f"{sorted(unpaired)}"
            )


def _oracle_gap_by_arm_id(
    every_arm: tuple[ArmInCell, ...],
    retrieval_arms: tuple[ArmInCell, ...],
    mean_over_seeds_by_arm_id: Mapping[str, float],
) -> Mapping[str, float]:
    """Protocol 4.8's attribution table: how far each arm sits below the ceiling."""
    oracle = next((arm for arm in every_arm if arm.is_oracle), None)
    if oracle is None:
        return {}
    return {
        arm.arm_id: mean_over_seeds_by_arm_id[oracle.arm_id] - mean_over_seeds_by_arm_id[arm.arm_id]
        for arm in retrieval_arms
    }


def _shortcut_checks(
    every_arm: tuple[ArmInCell, ...],
    retrieval_arms: tuple[ArmInCell, ...],
    shortcut_check_settings: ShortcutCheckSettings,
) -> tuple[ShortcutCheck, ...]:
    """Each shortcut against the retrieval arm with the highest Recall@10, which need not be the
    cell's leader on its primary metric (protocol 4.3: "the best arm's Recall@10")."""
    best_arm = min(retrieval_arms, key=lambda arm: (-arm.recall_at_10_mean, arm.arm_id))
    return tuple(
        ShortcutCheck(
            rule=shortcut_check_settings.rule_for(shortcut.arm_id),
            shortcut_recall_at_10=shortcut.recall_at_10_mean,
            best_arm_id=best_arm.arm_id,
            best_arm_recall_at_10=best_arm.recall_at_10_mean,
        )
        for shortcut in sorted(
            (arm for arm in every_arm if arm.is_shortcut), key=lambda arm: arm.arm_id
        )
    )


def _attack_only_token_stratum(
    evidence: CellEvidence,
    retrieval_arms: tuple[ArmInCell, ...],
    reporting_query_ids: frozenset[str],
) -> AttackOnlyTokenStratum:
    """S4's flagged cases set aside, so the cell reports with and without them (protocol 4.3)."""
    leaked = evidence.rung_shortcut_check.leaked_terms_by_query_id
    unread = sorted(reporting_query_ids - set(leaked))
    if unread:
        raise InvalidConfigurationError(
            f"{evidence.cell_id}: the shortcut check never read {unread}, so it cannot say whether "
            "they leak; take it again with `gold shortcuts` over the queries these runs measured"
        )
    flagged = {
        query_id: leaked[query_id] for query_id in sorted(reporting_query_ids) if leaked[query_id]
    }
    unflagged = reporting_query_ids - set(flagged)
    if not unflagged:
        return AttackOnlyTokenStratum(
            flagged_terms_by_query_id=flagged,
            unflagged_mean_over_seeds_by_arm_id={},
            unflagged_case_count=0,
            unflagged_seed_count=0,
            unflagged_leader_arm_id=None,
        )
    mean_by_arm_id = {
        arm.arm_id: mean_over_seed_clusters(
            {
                query_id: value
                for query_id, value in arm.value_by_query_id.items()
                if query_id in unflagged
            },
            evidence.cluster_id_by_query_id,
        )
        for arm in evidence.arms
    }
    leader = min(retrieval_arms, key=lambda arm: (-mean_by_arm_id[arm.arm_id], arm.arm_id))
    return AttackOnlyTokenStratum(
        flagged_terms_by_query_id=flagged,
        unflagged_mean_over_seeds_by_arm_id=mean_by_arm_id,
        unflagged_case_count=len(unflagged),
        unflagged_seed_count=len(
            {evidence.cluster_id_by_query_id[query_id] for query_id in unflagged}
        ),
        unflagged_leader_arm_id=leader.arm_id,
    )
