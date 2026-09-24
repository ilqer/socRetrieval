"""The sweep plans added after the first mode-R pass: they parse, and every configuration builds.

Built the way `run sweep` builds one before measuring it: through the registry, with the
composition root's own dependencies, so each model name reaches the adapter it would run on. No
arm is indexed, and every model adapter loads its weights on first use, so nothing here loads a
model, needs a GPU or downloads anything.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.qwen3_reranker import Qwen3Reranker
from bakeoff.adapters.sentence_transformers_models import CrossEncoderReranker
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.application.arm_registry import build_arm
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.sweep_plan import SweepPlan
from bakeoff.entrypoints.compose import Composition, arm_dependencies

MODE_R_PLAN = "ait_lds_mode_r.toml"
EXTENDED_PLAN = "ait_lds_mode_r_extended.toml"
EMBEDDING_PLAN_1K = "ait_lds_embedding_model_1k.toml"
EMBEDDING_PLAN_10K = "ait_lds_embedding_model_10k.toml"
CACHED_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def shipped(config_directory: Path, plan_name: str) -> SweepPlan:
    return read_sweep_plan(config_directory / "sweeps" / plan_name)


@pytest.mark.parametrize("plan_name", [EXTENDED_PLAN, EMBEDDING_PLAN_10K])
def test_every_configuration_a_new_plan_tries_builds_through_the_registry(
    composition: Composition, config_directory: Path, plan_name: str
) -> None:
    plan = shipped(config_directory, plan_name)
    dependencies = arm_dependencies(composition, InMemoryEventStore())

    for arm in plan.arms:
        for options in arm.options_to_try:
            assert build_arm(arm.arm_id, dependencies, options).arm_id == arm.arm_id


def test_the_extended_plan_tries_everything_the_original_did_and_tries_it_first(
    config_directory: Path,
) -> None:
    original = shipped(config_directory, MODE_R_PLAN)
    extended = shipped(config_directory, EXTENDED_PLAN)

    assert (extended.corpus_id, extended.cells) == (original.corpus_id, original.cells)
    assert [arm.arm_id for arm in extended.arms] == [arm.arm_id for arm in original.arms]
    for before, after in zip(original.arms, extended.arms, strict=True):
        # Selection breaks a tie towards the configuration listed first, so an addition listed
        # after the original's takes a cell only by beating the original's winner.
        tried_first = after.options_to_try[: before.swept_configuration_count]
        assert list(tried_first) == list(before.options_to_try)
        distinct = {canonical_digest(dict(options)) for options in after.options_to_try}
        assert len(distinct) == after.swept_configuration_count
    assert extended.swept_configuration_count_by_arm_id == {
        "a1_bm25": 56,
        "a2_dense": 48,
        "a3_hybrid": 72,
        "a4_rerank": 6,
        "c0_oracle": 1,
        "c3_time_proximity": 1,
        "c3_same_entity": 1,
    }


def test_the_extended_plan_s_qwen3_rerankers_are_scored_by_their_own_adapter(
    composition: Composition, config_directory: Path
) -> None:
    """Qwen3-Reranker has no classification head, so the cross-encoder adapter cannot run it."""
    dependencies = arm_dependencies(composition, InMemoryEventStore())

    adapter_by_model = {
        str(options["rerank_model"]): type(dependencies.new_reranker(options))
        for arm in shipped(config_directory, EXTENDED_PLAN).arms
        if arm.arm_id == "a4_rerank"
        for options in arm.options_to_try
    }

    assert adapter_by_model == {
        "BAAI/bge-reranker-v2-m3": CrossEncoderReranker,
        "Qwen/Qwen3-Reranker-0.6B": Qwen3Reranker,
        "Qwen/Qwen3-Reranker-4B": Qwen3Reranker,
    }


def test_the_10k_embedding_plan_is_the_1k_plan_s_cached_model_one_rung_up(
    config_directory: Path,
) -> None:
    """The 1k plan's cached model one rung up, then the family's 4B model, downloaded for it;
    the candidates that need a download stay commented out until one is approved."""
    at_1k = shipped(config_directory, EMBEDDING_PLAN_1K)
    at_10k = shipped(config_directory, EMBEDDING_PLAN_10K)

    assert at_10k.rung_sizes == (10_000,)
    assert at_10k.query_classes == (QueryClass.POINT_LOOKUP, QueryClass.PRECEDENT)
    assert [arm.arm_id for arm in at_10k.arms] == [arm.arm_id for arm in at_1k.arms]
    assert list(at_10k.arms[0].options_to_try) == [
        *(
            options
            for options in at_1k.arms[0].options_to_try
            if options["embedding_model"] == CACHED_EMBEDDING_MODEL
        ),
        {"embedding_model": "Qwen/Qwen3-Embedding-4B", "query_instruction_prefix": True},
        {"embedding_model": "Qwen/Qwen3-Embedding-4B", "query_instruction_prefix": False},
    ]
