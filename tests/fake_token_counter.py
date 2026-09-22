"""A deterministic stand-in for a model's tokeniser, so A0 is testable with no transformers present.

One token per whitespace-separated word. That is enough to check that A0 measures the rung, splits
on the budget and falls back when it overflows — and it is emphatically not a tokeniser: no real
one splits on spaces, and the counts here are wrong for every model in existence. Whether a given
corpus actually fits a given window is a question only the box can answer, against the real one.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.domain.protocol import ProtocolValue

MODEL_ID = "fake-word-tokeniser"


class FakeTokenCounter:
    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        """Takes the arm's options and ignores them: none of them change what this one does."""

    @property
    def model_id(self) -> str:
        return MODEL_ID

    def count(self, text: str) -> int:
        return len(text.split())
