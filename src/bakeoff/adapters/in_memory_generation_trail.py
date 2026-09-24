"""The test double: every case answered, in the order it was answered, nothing on disk."""

from __future__ import annotations

from bakeoff.domain.verdict_scoring import GeneratedCase


class InMemoryGenerationTrail:
    def __init__(self) -> None:
        self.generated: list[GeneratedCase] = []

    def record_generated(self, case: GeneratedCase) -> None:
        self.generated.append(case)
