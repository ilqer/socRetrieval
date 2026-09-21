"""The sweep pipeline as stages, each cached by everything beneath it (ARCHITECTURE.md 16).

Mode R is free per query and is not free per configuration: a configuration can force the corpus
to be re-tokenised or re-embedded. The axes are not equal, so the pipeline is not one function.
It is an ordered list of stages - normalise, template mine, render, tokenise, score lexically,
embed, fuse, cut - and each stage's product is keyed by its own settings **and every stage below
it**, so it survives a sweep over anything above.

A sweep over the BM25 parameters then re-uses one tokenisation; the fusion grid re-uses one pair
of ranked lists and touches no index at all. Written without this, the same sweep costs four
orders of magnitude more and produces identical numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue


@dataclass(frozen=True, slots=True)
class Stage:
    """One step of the pipeline, and the settings that change what it produces.

    Settings a stage cannot see do not belong in it. Putting the BM25 parameters on the tokenise
    stage would be harmless to read and would silently re-tokenise the corpus on every sweep step.
    """

    name: str
    settings: Mapping[str, ProtocolValue]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise InvalidConfigurationError("a stage needs a name")


@dataclass(frozen=True, slots=True)
class StagedPipeline:
    """The stages one configuration runs, in the order they depend on each other."""

    stages: tuple[Stage, ...]

    def __post_init__(self) -> None:
        names = [stage.name for stage in self.stages]
        if not names:
            raise InvalidConfigurationError("a pipeline runs at least one stage")
        if len(set(names)) != len(names):
            raise InvalidConfigurationError(f"a stage name repeats in the pipeline: {names}")

    def key_through(self, stage_name: str) -> str:
        """The identity of one stage's product: its settings, folded over every stage below it."""
        key = ""
        for stage in self.stages:
            key = canonical_digest({"stage": stage.name, "settings": stage.settings, "below": key})
            if stage.name == stage_name:
                return key
        raise InvalidConfigurationError(
            f"this pipeline does not run {stage_name}; it runs "
            f"{[stage.name for stage in self.stages]}"
        )


class StageCache[Product]:
    """One stage's products, held by key for as long as the sweep runs.

    One cache per stage rather than one cache for all of them, so a key can only ever hand back
    the kind of product its stage makes.
    """

    def __init__(self) -> None:
        self._by_key: dict[str, Product] = {}

    def build_once(self, key: str, build: Callable[[], Product]) -> Product:
        """The product for this key, building it only the first time it is asked for."""
        if key not in self._by_key:
            self._by_key[key] = build()
        return self._by_key[key]

    @property
    def build_count(self) -> int:
        """How many products this stage actually made, which is what a sweep is judged on."""
        return len(self._by_key)
