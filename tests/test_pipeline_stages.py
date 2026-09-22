"""Build once, score many (ARCHITECTURE.md section 16).

Written naively - rebuild the whole pipeline per configuration - a sweep over two BM25 parameters
re-tokenises the corpus for every one of them and costs four orders of magnitude more for results
that are identical. These tests are what says it does not.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.pipeline_stages import Stage, StageCache, StagedPipeline


def pipeline_of(chunk_unit: str, emit_subtokens: bool, k1: float) -> StagedPipeline:
    return StagedPipeline(
        (
            Stage("render", {"chunk_unit": chunk_unit}),
            Stage("tokenise", {"emit_subtokens": emit_subtokens}),
            Stage("score_lexically", {"k1": k1}),
        )
    )


def test_a_stage_key_ignores_the_stages_above_it() -> None:
    # Sweeping k1 must not re-tokenise: tokenisation cannot see k1 and its output cannot change.
    swept = pipeline_of("event", emit_subtokens=True, k1=0.9)
    also_swept = pipeline_of("event", emit_subtokens=True, k1=1.6)

    assert swept.key_through("tokenise") == also_swept.key_through("tokenise")
    assert swept.key_through("score_lexically") != also_swept.key_through("score_lexically")


def test_a_stage_key_changes_when_anything_below_it_changes() -> None:
    chunked_by_event = pipeline_of("event", emit_subtokens=True, k1=0.9)
    chunked_by_window = pipeline_of("session_window", emit_subtokens=True, k1=0.9)

    assert chunked_by_event.key_through("tokenise") != chunked_by_window.key_through("tokenise")


def test_a_stage_the_pipeline_does_not_run_is_refused_rather_than_keyed() -> None:
    with pytest.raises(InvalidConfigurationError, match="embed"):
        pipeline_of("event", emit_subtokens=True, k1=0.9).key_through("embed")


def tokenise_counting(builds: list[str], key: str) -> Callable[[], str]:
    """A stand-in for the tokeniser that records every time the sweep actually calls it."""

    def tokenise() -> str:
        builds.append(key)
        return f"tokens for {key}"

    return tokenise


def test_sweeping_a_stage_above_tokenisation_tokenises_once() -> None:
    builds: list[str] = []
    cache: StageCache[str] = StageCache()

    for k1 in (0.9, 1.2, 1.6):
        key = pipeline_of("event", emit_subtokens=True, k1=k1).key_through("tokenise")
        assert cache.build_once(key, tokenise_counting(builds, key)) == f"tokens for {key}"

    assert builds == [builds[0]]
    assert cache.build_count == 1


def test_the_cache_rebuilds_when_a_stage_below_it_moves() -> None:
    builds: list[str] = []
    cache: StageCache[str] = StageCache()

    for chunk_unit in ("event", "session_window"):
        key = pipeline_of(chunk_unit, emit_subtokens=True, k1=0.9).key_through("tokenise")
        cache.build_once(key, tokenise_counting(builds, key))

    assert cache.build_count == 2
