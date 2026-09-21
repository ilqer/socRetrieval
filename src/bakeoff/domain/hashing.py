"""How this project turns a set of settings into an identity, defined once.

Two hashing conventions in one project is two identities for the same configuration, and the day
they differ nothing says so: results computed under one are quietly pooled with results computed
under the other.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError


def canonical_digest(payload: Mapping[str, object]) -> str:
    """Sha256 over the payload in one canonical form: keys sorted, enums by value, no whitespace.

    A type this cannot canonicalise is refused rather than hashed by its memory address, which
    would give the same configuration a different identity on every process.
    """
    encoded = json.dumps(
        {key: _canonical(payload[key]) for key in sorted(payload)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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
