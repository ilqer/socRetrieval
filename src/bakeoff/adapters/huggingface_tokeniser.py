"""The real token counter: the generator's own tokeniser, loaded from `transformers`.

Imported inside the factory rather than at module scope, for the reason the dense stack is: the
package is an extra, `--all-groups` does not install one, and an arm that never asks for a count
never imports it. A0 is the only arm that asks.

The model identifier is the generator's, not a tokeniser of its own choosing. Two models with
different tokenisers give different counts for the same rung, and a count that does not come from
the model the case will actually be put to is a number about some other run.
"""

from __future__ import annotations

from typing import Any

from bakeoff.domain.errors import InvalidConfigurationError

MISSING_EXTRA = (
    "the longcontext extra is not installed: run `uv sync --all-extras`. "
    "`--all-groups` installs dependency groups and never an optional extra"
)


class HuggingFaceTokenCounter:
    """Fills `TokenCounter` for a named generator model."""

    def __init__(self, model_id: str) -> None:
        if not model_id.strip():
            raise InvalidConfigurationError(
                "a token counter needs the generator's model identifier; counting with some "
                "other model's tokeniser measures a run that was never made"
            )
        self._model_id = model_id
        self._tokeniser: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def count(self, text: str) -> int:
        """Special tokens are left out: they belong to the prompt's overhead, which the budget
        already reserves, and counting them per call would charge the corpus for them twice."""
        return len(self._loaded().encode(text, add_special_tokens=False))

    def _loaded(self) -> Any:
        if self._tokeniser is None:
            self._tokeniser = _auto_tokeniser(self._model_id)
        return self._tokeniser


def _auto_tokeniser(model_id: str) -> Any:
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    return AutoTokenizer.from_pretrained(model_id)
