"""One cell of the Phase 4 tables: its decision, and how much the cell could have told apart.

Protocol 4.8: one table per corpus x class x rung, never pooled, and a decision table whose cell
is a winner or a tied set with its tie-break reason. Protocol 4.4: a cell whose class the corpus
cannot supply is reported as underpowered with its minimum detectable difference, never padded.

Only retrieval arms compete for a cell. The controls sit beside them as what they are: C0 is the
ceiling, so it would win every cell it entered, and a C3 shortcut that reaches the best arm is a
fact about the ground truth rather than a recommendation (BUILD-PLAN phase 3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.domain.cell_decisions import ArmCost, CellDecision, decide_cell
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import (
    CellMeasurements,
    MetricScale,
    PerArmMeasurements,
    SignificanceSettings,
    minimum_detectable_difference,
)

_BINARY_METRIC_PREFIXES = ("hit_at_", "all_steps_found_at_")
"""A hit, or a whole chain found, is a yes or a no per query, and takes exact McNemar; every other
mode-R metric is a fraction per query and takes the paired bootstrap (protocol 4.6)."""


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
    corpus_id: str
    query_class: QueryClass
    rung_size: int
    arms: tuple[RecordedArm, ...]


@dataclass(frozen=True, slots=True)
class ArmInCell:
    """One arm's line of a cell, on the cell's primary metric."""

    arm_id: str
    primary_metric_mean: float
    p95_latency_ms: float
    index_build_seconds: float
    value_by_query_id: Mapping[str, float]

    @property
    def is_control(self) -> bool:
        """C0 to C3 are controls and A0 to A6 are retrieval arms (ARCHITECTURE section 1)."""
        return self.arm_id.startswith("c")

    @property
    def is_oracle(self) -> bool:
        return self.arm_id.startswith("c0_")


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

    @property
    def cell_id(self) -> str:
        return f"{self.corpus_id}/{self.query_class.value}/{self.rung_size}"


@dataclass(frozen=True, slots=True)
class CellReport:
    evidence: CellEvidence
    decision: CellDecision
    leader_arm_id: str
    runner_up_arm_id: str
    minimum_detectable_difference: float
    """For the leader against the runner-up: the one difference this cell most needs to resolve."""
    reporting_case_count: int
    reporting_seed_count: int
    oracle_gap_by_arm_id: Mapping[str, float]
    best_shortcut_arm_id: str | None

    @property
    def is_underpowered(self) -> bool:
        return self.evidence.independent_seed_count < self.evidence.minimum_seed_count

    @property
    def does_a_shortcut_reach_the_leader(self) -> bool:
        if self.best_shortcut_arm_id is None:
            return False
        mean_by_arm_id = {arm.arm_id: arm.primary_metric_mean for arm in self.evidence.arms}
        return mean_by_arm_id[self.best_shortcut_arm_id] >= mean_by_arm_id[self.leader_arm_id]


def metric_scale_of(metric_name: str) -> MetricScale:
    if metric_name.startswith(_BINARY_METRIC_PREFIXES):
        return MetricScale.BINARY
    return MetricScale.CONTINUOUS


def report_cell(evidence: CellEvidence, settings: SignificanceSettings) -> CellReport:
    """The cell's decision among its retrieval arms, with its power and its controls beside it."""
    retrieval_arms = tuple(arm for arm in evidence.arms if not arm.is_control)
    if len(retrieval_arms) < 2:
        raise InvalidConfigurationError(
            f"{evidence.cell_id} holds {[arm.arm_id for arm in retrieval_arms]}; a decision needs "
            "two retrieval arms"
        )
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
    leader, runner_up = sorted(
        retrieval_arms, key=lambda arm: (-arm.primary_metric_mean, arm.arm_id)
    )[:2]
    reporting_query_ids = set(leader.value_by_query_id)
    return CellReport(
        evidence=evidence,
        decision=decision,
        leader_arm_id=leader.arm_id,
        runner_up_arm_id=runner_up.arm_id,
        minimum_detectable_difference=minimum_detectable_difference(
            measurements, leader.arm_id, runner_up.arm_id, settings
        ),
        reporting_case_count=len(reporting_query_ids),
        reporting_seed_count=len(
            {evidence.cluster_id_by_query_id[query_id] for query_id in reporting_query_ids}
        ),
        oracle_gap_by_arm_id=_oracle_gap_by_arm_id(evidence.arms, retrieval_arms),
        best_shortcut_arm_id=_best_shortcut_arm_id(evidence.arms),
    )


def _oracle_gap_by_arm_id(
    every_arm: tuple[ArmInCell, ...], retrieval_arms: tuple[ArmInCell, ...]
) -> Mapping[str, float]:
    """Protocol 4.8's attribution table: how far each arm sits below the ceiling."""
    oracle = next((arm for arm in every_arm if arm.is_oracle), None)
    if oracle is None:
        return {}
    return {
        arm.arm_id: oracle.primary_metric_mean - arm.primary_metric_mean for arm in retrieval_arms
    }


def _best_shortcut_arm_id(every_arm: tuple[ArmInCell, ...]) -> str | None:
    shortcuts = [arm for arm in every_arm if arm.is_control and not arm.is_oracle]
    if not shortcuts:
        return None
    return max(shortcuts, key=lambda arm: (arm.primary_metric_mean, arm.arm_id)).arm_id
