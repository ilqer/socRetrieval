"""What a run was, written before the run writes anything else (ARCHITECTURE.md section 10).

A results table without its manifest is a column of numbers nobody can defend: the manifest is
what says which code, which corpus, which lockfile and which machine produced them.
"""

from __future__ import annotations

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
    swept_configuration_count: int = 1
    """Protocol `sweep.record_configurations_tried`: how much this arm tried before reporting one
    configuration. An asymmetry between arms is legitimate, but it has to be visible here."""

    def __post_init__(self) -> None:
        if not self.run_id:
            raise InvalidConfigurationError("a run needs an identifier")
        if self.started_at_utc.tzinfo is None:
            raise InvalidConfigurationError(f"{self.run_id}: started_at_utc carries no timezone")
        if self.swept_configuration_count < 1:
            raise InvalidConfigurationError(
                f"{self.run_id}: a run that reports a configuration tried at least one"
            )
