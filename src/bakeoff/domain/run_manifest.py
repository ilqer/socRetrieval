"""What a run was, written before the run writes anything else (ARCHITECTURE.md section 10).

A results table without its manifest is a column of numbers nobody can defend: the manifest is
what says which code, which corpus, which lockfile and which machine produced them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from bakeoff.domain.errors import InvalidConfigurationError


@dataclass(frozen=True, slots=True)
class RunManifest:
    run_id: str
    config_hash: str
    protocol_version: str
    corpus_manifest_hash: str
    code_revision: str
    lockfile_hash: str
    hardware_profile: str
    started_at_utc: datetime
    swept_configuration_count_by_arm_id: Mapping[str, int]
    """Protocol `sweep.record_configurations_tried`: how much each arm tried before reporting its
    one configuration per cell. Per arm rather than per run, because that is the shape of the
    thing: an arm that swept 5,120 configurations had more chances to look good than one that
    swept twelve, and a single total for the run hides exactly the asymmetry this records."""

    def __post_init__(self) -> None:
        if not self.run_id:
            raise InvalidConfigurationError("a run needs an identifier")
        if self.started_at_utc.tzinfo is None:
            raise InvalidConfigurationError(f"{self.run_id}: started_at_utc carries no timezone")
        if not self.swept_configuration_count_by_arm_id:
            raise InvalidConfigurationError(f"{self.run_id}: no arm recorded what it swept")
        for arm_id, count in sorted(self.swept_configuration_count_by_arm_id.items()):
            if count < 1:
                raise InvalidConfigurationError(
                    f"{self.run_id}: {arm_id} reported a configuration, so it tried at least one"
                )
