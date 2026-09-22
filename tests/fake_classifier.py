"""A deterministic stand-in for the random forest, so C1 is testable with no scikit-learn present.

It is not a forest and does not pretend to be: it remembers the vectors it was fitted on and
calls a window an attack when its vector is nearer to a fitted attack window than to a fitted
benign one, by plain Euclidean distance. That is enough to test C1's wiring — the windowing, the
vocabulary, the chronological split, the verdict it emits. Anything about what a forest actually
learns belongs on the box against the real one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from bakeoff.domain.protocol import ProtocolValue

MODEL_ID = "fake-nearest-window"


class FakeClassifier:
    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        """Takes the control's options and ignores them: none of them change what this one does."""
        self._attacks: list[Sequence[float]] = []
        self._benign: list[Sequence[float]] = []

    @property
    def model_id(self) -> str:
        return MODEL_ID

    def fit(self, vectors: Sequence[Sequence[float]], labels: Sequence[bool]) -> None:
        self._attacks = [
            vector for vector, is_attack in zip(vectors, labels, strict=True) if is_attack
        ]
        self._benign = [
            vector for vector, is_attack in zip(vectors, labels, strict=True) if not is_attack
        ]

    def predict_is_attack(self, vectors: Sequence[Sequence[float]]) -> tuple[bool, ...]:
        return tuple(self._is_attack(vector) for vector in vectors)

    def _is_attack(self, vector: Sequence[float]) -> bool:
        """Nothing fitted as an attack means nothing can be one: a model that never saw an attack
        has not learned to be cautious, it has learned nothing."""
        if not self._attacks:
            return False
        nearest_attack = min(_distance(vector, fitted) for fitted in self._attacks)
        if not self._benign:
            return True
        return nearest_attack <= min(_distance(vector, fitted) for fitted in self._benign)


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((one - other) ** 2 for one, other in zip(left, right, strict=True)))
