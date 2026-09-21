from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError, UnknownProtocolParameterError

type ProtocolValue = (
    str | int | float | bool | tuple[ProtocolValue, ...] | Mapping[str, ProtocolValue]
)


class ParameterStatus(Enum):
    """Why a value has the value it has, which decides how it may be reported."""

    FROZEN = "frozen"
    BENCHMARK_VARIABLE = "benchmark_variable"
    NO_EVIDENCE = "no_evidence"


@dataclass(frozen=True, slots=True)
class ProtocolEntry:
    path: str
    value: ProtocolValue
    status: ParameterStatus
    source: str
    sweep: tuple[ProtocolValue, ...] | None = None

    def __post_init__(self) -> None:
        if not self.path:
            raise InvalidConfigurationError("a protocol entry needs a path")
        if not self.source.strip():
            raise InvalidConfigurationError(f"{self.path} carries no provenance")

    @property
    def is_swept(self) -> bool:
        return self.sweep is not None

    @property
    def is_reportable_as_a_finding(self) -> bool:
        """A start value with no evidence behind it is a place to begin, never a result."""
        return self.status is ParameterStatus.FROZEN


@dataclass(frozen=True, slots=True)
class TemplateMask:
    """One typed mask applied before template mining.

    Order is part of the contract: typed masks run before the generic hex and number masks, or an
    address becomes three number tokens, collapses into a different template, and every template
    identifier - and therefore every config hash - changes.
    """

    name: str
    pattern: str
    placeholder: str


@dataclass(frozen=True, slots=True)
class ProtocolConstants:
    """Every shared constant, loaded once. Nothing outside this object restates one."""

    version: str
    frozen_on: str
    entries: Mapping[str, ProtocolEntry]
    template_masks: tuple[TemplateMask, ...]

    def __post_init__(self) -> None:
        if not self.template_masks:
            raise InvalidConfigurationError("no template masks are defined")
        names = [mask.name for mask in self.template_masks]
        if len(set(names)) != len(names):
            raise InvalidConfigurationError(f"template mask names repeat: {names}")

    def require_entry(self, path: str) -> ProtocolEntry:
        try:
            return self.entries[path]
        except KeyError as absent:
            raise UnknownProtocolParameterError(
                f"config/protocol.toml defines no {path}"
            ) from absent

    def require_value(self, path: str) -> ProtocolValue:
        return self.require_entry(path).value

    def require_integer(self, path: str) -> int:
        value = self.require_value(path)
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidConfigurationError(f"{path} is not an integer: {value!r}")
        return value

    def require_decimal(self, path: str) -> float:
        value = self.require_value(path)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise InvalidConfigurationError(f"{path} is not a number: {value!r}")
        return float(value)

    def require_text(self, path: str) -> str:
        value = self.require_value(path)
        if not isinstance(value, str):
            raise InvalidConfigurationError(f"{path} is not text: {value!r}")
        return value

    def require_flag(self, path: str) -> bool:
        value = self.require_value(path)
        if not isinstance(value, bool):
            raise InvalidConfigurationError(f"{path} is not a flag: {value!r}")
        return value

    def require_integers(self, path: str) -> tuple[int, ...]:
        values = self._require_sequence(path)
        if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
            raise InvalidConfigurationError(f"{path} is not a list of integers: {values!r}")
        return tuple(int(item) for item in values if isinstance(item, int))

    def require_texts(self, path: str) -> tuple[str, ...]:
        values = self._require_sequence(path)
        if any(not isinstance(item, str) for item in values):
            raise InvalidConfigurationError(f"{path} is not a list of text: {values!r}")
        return tuple(item for item in values if isinstance(item, str))

    def require_mapping(self, path: str) -> Mapping[str, ProtocolValue]:
        value = self.require_value(path)
        if not isinstance(value, Mapping):
            raise InvalidConfigurationError(f"{path} is not a table: {value!r}")
        return value

    def require_sweep(self, path: str) -> tuple[ProtocolValue, ...]:
        entry = self.require_entry(path)
        if entry.sweep is None:
            raise InvalidConfigurationError(f"{path} defines no sweep set")
        return entry.sweep

    def template_miner_fingerprint(self) -> str:
        """Identifies the miner configuration and its mask set as one value for the config hash."""
        mining_values = {
            path: repr(entry.value)
            for path, entry in sorted(self.entries.items())
            if path.startswith("template_mining.")
        }
        masks = [[mask.name, mask.pattern, mask.placeholder] for mask in self.template_masks]
        payload = json.dumps(
            {"parameters": mining_values, "masks": masks}, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def paths_with_status(self, status: ParameterStatus) -> tuple[str, ...]:
        return tuple(sorted(path for path, entry in self.entries.items() if entry.status is status))

    def _require_sequence(self, path: str) -> tuple[ProtocolValue, ...]:
        value = self.require_value(path)
        if not isinstance(value, tuple):
            raise InvalidConfigurationError(f"{path} is not a list: {value!r}")
        return value
