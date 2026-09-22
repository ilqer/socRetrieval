"""The real classifier: a random forest from scikit-learn (protocol `controls.c1_classical`).

Imported inside the constructor rather than at module scope, for the same reason the dense stack
is: `classical` is an extra, `--all-groups` does not install it, and the laptop that writes this
code has no need of it. A control that is never built never imports one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from bakeoff.domain.errors import InvalidConfigurationError

MISSING_EXTRA = (
    "the classical extra is not installed: run `uv sync --all-extras`. `--all-groups` installs "
    "dependency groups and never an optional extra"
)


class RandomForestClassifier:
    """Fills `Classifier`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, tree_count: int, max_features: str, random_seed: int) -> None:
        self._tree_count = tree_count
        self._max_features = max_features
        self._random_seed = random_seed
        self._forest: Any | None = None

    @property
    def model_id(self) -> str:
        return f"random_forest_{self._tree_count}_{self._max_features}"

    def fit(self, vectors: Sequence[Sequence[float]], labels: Sequence[bool]) -> None:
        if not vectors:
            raise InvalidConfigurationError(
                "no training windows: a forest fitted on nothing would answer every query the same"
            )
        forest = _forest(self._tree_count, self._max_features, self._random_seed)
        forest.fit([list(vector) for vector in vectors], list(labels))
        self._forest = forest

    def predict_is_attack(self, vectors: Sequence[Sequence[float]]) -> tuple[bool, ...]:
        if self._forest is None:
            raise InvalidConfigurationError("predict before fit; nothing has been learned")
        predicted = self._forest.predict([list(vector) for vector in vectors])
        return tuple(bool(value) for value in predicted)


def _forest(tree_count: int, max_features: str, random_seed: int) -> Any:
    try:
        from sklearn.ensemble import (  # noqa: PLC0415
            RandomForestClassifier as SklearnRandomForest,
        )
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    # Seeded, because a forest is randomised and an unseeded one makes a rung unreproducible.
    return SklearnRandomForest(
        n_estimators=tree_count, max_features=max_features, random_state=random_seed
    )
