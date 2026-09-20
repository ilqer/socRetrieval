from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuleViolation:
    """One named rule that did not hold, reported by `corpus verify` and `gold validate` alike."""

    rule: str
    detail: str
