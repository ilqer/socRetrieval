"""A3 and A4: both legs, fused, and then reranked.

Through the fakes, so what is checked is the wiring rather than the retrieval quality: that both
legs are searched and fused, that a document only one leg found survives, that A4 pools wide
before it cuts, and that A4's ranking is the reranker's rather than the fusion's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import pytest

from bakeoff.adapters.hybrid_arms import (
    HYBRID_ARM_ID,
    RERANK_ARM_ID,
    HybridArm,
    RerankArm,
)
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, build_arm, is_registered
from bakeoff.domain.errors import IndexBuildError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import IndexedDocument, ScoredDocument
from event_builders import make_event
from fake_embedding_model import SECONDS_PER_DOCUMENT, FakeEmbeddingModel
from fake_lexical_index import FakeLexicalIndex
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import make_query

EVENTS = (
    make_event("e1", "09:00:00", user="alice", source_ip="10.0.0.1", message="accepted password"),
    make_event("e2", "09:01:00", user="bob", source_ip="10.0.0.2", message="failed password"),
    make_event("e3", "09:02:00", user="root", message="cron session opened"),
    make_event("e4", "09:03:00", user="alice", message="sudo systemctl restart nginx"),
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=4
)


class RecordingReranker(FakeReranker):
    """Ranks the pool backwards by identifier, so A4's output can only have come from here."""

    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        super().__init__(_options)
        self.pool_sizes: list[int] = []

    def rerank(
        self, _query_text: str, candidates: Sequence[IndexedDocument], depth: int
    ) -> tuple[ScoredDocument, ...]:
        self.pool_sizes.append(len(candidates))
        backwards = sorted(candidates, key=lambda item: item.document_id, reverse=True)
        return tuple(
            ScoredDocument(document_id=item.document_id, score=float(len(backwards) - place))
            for place, item in enumerate(backwards)
        )[:depth]


def dependencies_of(
    protocol: ProtocolConstants, reranker: FakeReranker | None = None
) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return ArmDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_lexical_index=FakeLexicalIndex,
        new_vector_index=lambda _options: NumpyVectorIndex(),
        new_embedding_model=FakeEmbeddingModel,
        new_reranker=lambda _options: reranker or FakeReranker(),
        new_token_counter=FakeTokenCounter,
    )


def asking(text: str) -> EvaluationQuery:
    return replace(make_query("q1", corpus_id="fixture", minimum_rung=12), text=text)


def test_both_arms_are_registered() -> None:
    assert is_registered(HYBRID_ARM_ID)
    assert is_registered(RERANK_ARM_ID)


def test_the_registry_builds_each_from_its_identifier(protocol: ProtocolConstants) -> None:
    assert build_arm(HYBRID_ARM_ID, dependencies_of(protocol), {}).arm_id == HYBRID_ARM_ID
    assert build_arm(RERANK_ARM_ID, dependencies_of(protocol), {}).arm_id == RERANK_ARM_ID


def test_the_hybrid_finds_what_the_lexical_leg_alone_would_miss(
    protocol: ProtocolConstants,
) -> None:
    """The fake lexical index drops a document sharing no term; the dense leg scores them all."""
    lexical_only = FakeLexicalIndex()
    lexical_only.build([IndexedDocument(document_id="d", text="accepted password")])
    assert lexical_only.search("zzz", 4) == ()

    arm = HybridArm(HYBRID_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    assert arm.retrieve(asking("zzz"), depth=4).evidence != ()


def test_the_hybrid_reports_both_legs_as_one_index(protocol: ProtocolConstants) -> None:
    """Two legs are what A3 is, so their cost is one arm's cost rather than two half-arms."""
    arm = HybridArm(HYBRID_ARM_ID, dependencies_of(protocol), {})

    statistics = arm.index(SLICE)

    assert statistics.document_count == len(EVENTS)
    assert statistics.size_bytes > 0
    # The dense leg's cost is its embedding; the vector index alone reports none.
    assert statistics.build_seconds >= SECONDS_PER_DOCUMENT * len(EVENTS)


def test_the_hybrid_ranks_a_document_both_legs_found_above_one_only_one_found(
    protocol: ProtocolConstants,
) -> None:
    arm = HybridArm(HYBRID_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("cron session opened"), depth=4)

    assert result.ranked_event_ids[0] == "e3"


def test_the_sweep_can_move_the_hybrid_to_the_convex_combination(
    protocol: ProtocolConstants,
) -> None:
    arm = HybridArm(
        HYBRID_ARM_ID,
        dependencies_of(protocol),
        {"fusion_method": "convex_combination_min_max_normalised", "convex_dense_weight": 1.0},
    )
    arm.index(SLICE)

    result = arm.retrieve(asking("cron session opened"), depth=4)

    assert result.evidence != ()
    assert result.arm_id == HYBRID_ARM_ID


def test_rerank_pools_wider_than_the_depth_it_returns(protocol: ProtocolConstants) -> None:
    # rerank.candidate_pool_size is 100; below about fifty the reranker never sees the gold item.
    reranker = RecordingReranker()
    arm = RerankArm(RERANK_ARM_ID, dependencies_of(protocol, reranker), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("password"), depth=1)

    assert reranker.pool_sizes == [len(EVENTS)]
    assert len(result.evidence) == 1


def test_the_reranked_order_is_the_reranker_s_and_not_the_fusion_s(
    protocol: ProtocolConstants,
) -> None:
    reranker = RecordingReranker()
    arm = RerankArm(RERANK_ARM_ID, dependencies_of(protocol, reranker), {})
    arm.index(SLICE)

    fused = HybridArm(HYBRID_ARM_ID, dependencies_of(protocol), {})
    fused.index(SLICE)

    reranked_ids = arm.retrieve(asking("password"), depth=4).ranked_event_ids
    fused_ids = fused.retrieve(asking("password"), depth=4).ranked_event_ids

    assert reranked_ids == tuple(sorted(reranked_ids, reverse=True))
    assert reranked_ids != fused_ids


def test_retrieving_before_indexing_has_nothing_to_search(protocol: ProtocolConstants) -> None:
    with pytest.raises(IndexBuildError, match="retrieve before index"):
        HybridArm(HYBRID_ARM_ID, dependencies_of(protocol), {}).retrieve(asking("x"), depth=1)

    with pytest.raises(IndexBuildError, match="retrieve before index"):
        RerankArm(RERANK_ARM_ID, dependencies_of(protocol), {}).retrieve(asking("x"), depth=1)


def test_the_two_arms_are_two_configurations(protocol: ProtocolConstants) -> None:
    """A4 names the reranker in its digest; A3 has none to name."""
    hybrid = HybridArm(HYBRID_ARM_ID, dependencies_of(protocol), {})
    hybrid.index(SLICE)
    rerank = RerankArm(RERANK_ARM_ID, dependencies_of(protocol), {})
    rerank.index(SLICE)

    first = hybrid.retrieve(asking("password"), depth=1).config_hash
    second = rerank.retrieve(asking("password"), depth=1).config_hash

    assert first != second
