"""What a sweep will try, and what it settled on (ARCHITECTURE.md section 16.1).

Sweep **extent** is each arm's own decision, taken in the phase that builds it, once that arm's
costs are measured rather than estimated. A lexical sweep of several thousand configurations and
a dense sweep of a dozen are both legitimate.

What is not the arm's decision is how its configuration is **chosen**, and that is what these
types hold: selection happens on the tuning split, one configuration per arm per cell reaches the
results table, and the extent an arm swept is recorded rather than assumed. Without the last two,
an arm that tried 5,120 configurations has thousands more chances to look good than one that
tried twelve, and the multiplicity correction never sees it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.metrics import RetrievalMetrics
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.query_split import SplitRole
from bakeoff.domain.run_configuration import RunConfiguration


@dataclass(frozen=True, slots=True)
class ArmSweep:
    """One arm and the configurations its own phase decided to try."""

    arm_id: str
    options_to_try: tuple[Mapping[str, ProtocolValue], ...]

    def __post_init__(self) -> None:
        if not self.arm_id.strip():
            raise InvalidConfigurationError("an arm sweep needs an arm identifier")
        if not self.options_to_try:
            raise InvalidConfigurationError(
                f"{self.arm_id} sweeps nothing; an arm with no options still tries one "
                "configuration, written as an empty option set"
            )

    @property
    def swept_configuration_count(self) -> int:
        return len(self.options_to_try)

    def offers(self, options: Mapping[str, ProtocolValue]) -> bool:
        """Whether this is one of the configurations the arm's phase decided to try."""
        return any(dict(options) == dict(offered) for offered in self.options_to_try)


@dataclass(frozen=True, slots=True)
class SweepPlan:
    """Every cell a sweep will visit, and every arm it will measure in each one."""

    corpus_id: str
    rung_sizes: tuple[int, ...]
    query_classes: tuple[QueryClass, ...]
    arms: tuple[ArmSweep, ...]

    def __post_init__(self) -> None:
        if not self.rung_sizes or not self.query_classes or not self.arms:
            raise InvalidConfigurationError(
                f"{self.corpus_id}: a sweep needs at least one rung, one class and one arm"
            )
        arm_ids = [arm.arm_id for arm in self.arms]
        if len(set(arm_ids)) != len(arm_ids):
            raise InvalidConfigurationError(f"an arm is planned twice: {sorted(arm_ids)}")

    @property
    def cells(self) -> tuple[tuple[int, QueryClass], ...]:
        return tuple(
            (rung_size, query_class)
            for rung_size in self.rung_sizes
            for query_class in self.query_classes
        )

    @property
    def swept_configuration_count_by_arm_id(self) -> Mapping[str, int]:
        """What the run manifest records, so an asymmetry between arms stays visible."""
        return {arm.arm_id: arm.swept_configuration_count for arm in self.arms}


@dataclass(frozen=True, slots=True)
class SelectedConfiguration:
    """The one configuration an arm reports in one cell, and the score that chose it."""

    arm_id: str
    rung_size: int
    query_class: QueryClass
    options: Mapping[str, ProtocolValue]
    selection_metric: str
    selection_score: float
    swept_configuration_count: int

    @property
    def cell(self) -> tuple[str, int, QueryClass]:
        return (self.arm_id, self.rung_size, self.query_class)


@dataclass(frozen=True, slots=True)
class ClosedSelection:
    """Selection, finished. The reporting split is not read until one of these exists.

    Closing it is a step rather than a state because the protocol treats it as one: the reporting
    split is touched once, by the winner, after selection is closed
    (`sweep.reporting_split_used_for_selection`).
    """

    corpus_id: str
    chosen: tuple[SelectedConfiguration, ...]

    def __post_init__(self) -> None:
        seen: set[tuple[str, int, QueryClass]] = set()
        for configuration in self.chosen:
            if configuration.cell in seen:
                raise InvalidConfigurationError(
                    f"{configuration.arm_id} reports twice in "
                    f"{configuration.rung_size}/{configuration.query_class.value}; the protocol "
                    "reports one configuration per arm per cell"
                )
            seen.add(configuration.cell)

    def for_cell(
        self, arm_id: str, rung_size: int, query_class: QueryClass
    ) -> SelectedConfiguration:
        for configuration in self.chosen:
            if configuration.cell == (arm_id, rung_size, query_class):
                return configuration
        raise InvalidConfigurationError(
            f"selection closed without {arm_id} in {rung_size}/{query_class.value}"
        )

    def covers(self, arm_id: str, rung_size: int, query_class: QueryClass) -> bool:
        return any(
            configuration.cell == (arm_id, rung_size, query_class) for configuration in self.chosen
        )


@dataclass(frozen=True, slots=True)
class MeasuredConfiguration:
    """One configuration's numbers the moment they exist, and how far its split has got.

    What a sweep that dies keeps. The results table commits whole or not at all, so everything a
    crash interrupts survives only as a trail of these, in the order they were measured, and a
    sweep resumed from that trail reads them back (`RecordedMeasurement`).
    """

    split_role: SplitRole
    run_configuration: RunConfiguration
    cell_digest: str
    """What the configuration was measured on that its config hash does not name: the build of
    the rung, the side of the split, and every query on that side, in full and in order."""
    metrics: RetrievalMetrics
    selection_metric: str
    measurement_seconds: float
    """What measuring it took, even when it was reused: then it is what it took the first time."""
    is_reused: bool
    """Read back from an earlier sweep's trail rather than measured by this one."""
    measured_count: int
    """This one included, counted from the start of its split, reused ones too."""
    planned_count: int
    """Every measurement its split will take, so the trail says how far there is still to go."""

    @property
    def recorded(self) -> RecordedMeasurement:
        """What a trail keeps of this measurement, and so what a resumed sweep reads back."""
        return RecordedMeasurement(
            config_hash=self.run_configuration.config_hash,
            arm_cell_id=self.run_configuration.arm_cell_id,
            split_role=self.split_role,
            cell_digest=self.cell_digest,
            metrics=self.metrics,
            measurement_seconds=self.measurement_seconds,
        )


@dataclass(frozen=True, slots=True)
class RecordedMeasurement:
    """One configuration's numbers as a sweep's trail keeps them, read back by a later sweep.

    What `run sweep --resume-from` reuses instead of measuring again. It is found again by
    `reuse_key`: the config hash, the arm's slot in its cell, the side of the split and the cell
    digest, so a measurement is reused only where nothing that determined it has changed. Its
    costs come back with it, because they are what measuring it took.
    """

    config_hash: str
    arm_cell_id: str
    split_role: SplitRole
    cell_digest: str
    metrics: RetrievalMetrics
    measurement_seconds: float

    @property
    def reuse_key(self) -> tuple[str, str, SplitRole, str]:
        return (self.config_hash, self.arm_cell_id, self.split_role, self.cell_digest)
