from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import QueryClass

UNRESOLVED = "pending"


def _canonical(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, tuple | list):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise InvalidConfigurationError(f"{type(value).__name__} cannot enter a config hash")


@dataclass(frozen=True, slots=True)
class RunConfiguration:
    """One cell of the matrix, plus everything the protocol holds constant across arms.

    The config hash is derived from this object's own fields, so a setting added here enters the
    hash without anyone remembering to extend a list. Runs with different hashes are never pooled.
    """

    corpus_id: str
    rung_size: int
    query_class: QueryClass
    arm_id: str
    arm_options: Mapping[str, ProtocolValue]

    generator_model_version: str
    prompt_template_id: str
    evidence_block_format: str
    generator_temperature: float
    generator_max_output_tokens: int
    corpus_record_id: str
    corpus_manifest_hash: str
    rung_manifest_hash: str
    subsample_seed: int
    normalisation_revision: str
    template_miner_config_hash: str
    evidence_ordering_rule: str
    per_event_token_cap: int
    hardware_profile: str
    lockfile_hash: str

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, str) and not value.strip():
                raise InvalidConfigurationError(f"{field.name} is empty")

    @property
    def config_hash(self) -> str:
        payload = {field.name: _canonical(getattr(self, field.name)) for field in fields(self)}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def short_config_hash(self) -> str:
        return self.config_hash[:12]

    @property
    def cell_id(self) -> str:
        return f"{self.corpus_id}/{self.query_class.value}/{self.rung_size}/{self.arm_id}"

    @property
    def is_fully_resolved(self) -> bool:
        """False while any field still carries the placeholder a later phase must replace."""
        return not any(
            getattr(self, field.name) == UNRESOLVED
            for field in fields(self)
            if isinstance(getattr(self, field.name), str)
        )

    @property
    def unresolved_field_names(self) -> tuple[str, ...]:
        return tuple(
            field.name for field in fields(self) if getattr(self, field.name) == UNRESOLVED
        )
