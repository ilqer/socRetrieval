"""A1 end to end: a rung in the store, a query in, a ranked list of event ids out.

Through the real index rather than the fake, because what A1 is for is exactly the part the fake
does not do. The Open/Closed gate is checked here too: this file and one line in `compose` are
the whole of what adding the arm touched.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

from bakeoff.adapters.bm25_arm import ARM_ID, Bm25Arm
from bakeoff.adapters.bm25s_lexical_index import Bm25sLexicalIndex, Bm25sOptions
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, build_arm, is_registered
from bakeoff.application.ports import LexicalIndex
from bakeoff.domain.chunking import ChunkUnit
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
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


def dependencies_of(protocol: ProtocolConstants) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)

    def new_lexical_index(options: Mapping[str, ProtocolValue]) -> LexicalIndex:
        return Bm25sLexicalIndex(Bm25sOptions.from_arm_options(protocol, options), SystemClock())

    return ArmDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_lexical_index=new_lexical_index,
        new_vector_index=lambda _options: NumpyVectorIndex(),
        new_embedding_model=FakeEmbeddingModel,
        new_reranker=FakeReranker,
        new_token_counter=FakeTokenCounter,
    )


def asking(text: str) -> EvaluationQuery:
    return replace(make_query("q1", corpus_id="fixture", minimum_rung=12), text=text)


def test_the_arm_is_registered_under_its_identifier() -> None:
    assert is_registered(ARM_ID)


def test_the_registry_builds_it_from_an_identifier_and_options(
    protocol: ProtocolConstants,
) -> None:
    arm = build_arm(ARM_ID, dependencies_of(protocol), {"k1": 0.9})

    assert arm.arm_id == ARM_ID


def test_it_finds_the_event_whose_text_answers_the_query(protocol: ProtocolConstants) -> None:
    arm = Bm25Arm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("cron session opened"), depth=10)

    assert result.ranked_event_ids[0] == "e3"


def test_an_address_is_findable_because_the_tokeniser_kept_it_whole(
    protocol: ProtocolConstants,
) -> None:
    arm = Bm25Arm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("10.0.0.2"), depth=10)

    assert result.ranked_event_ids == ("e2",)


def test_the_list_is_ranked_from_one_and_cut_to_the_depth_asked_for(
    protocol: ProtocolConstants,
) -> None:
    arm = Bm25Arm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("alice password sudo cron"), depth=2)

    assert [evidence.rank for evidence in result.evidence] == [1, 2]
    assert len(result.ranked_event_ids) == 2


def test_the_evidence_carries_each_event_s_own_rendered_text(
    protocol: ProtocolConstants,
) -> None:
    arm = Bm25Arm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("cron"), depth=5)

    assert "cron session opened" in result.evidence[0].rendered_text


def test_a_chunked_document_expands_back_into_the_events_it_covers(
    protocol: ProtocolConstants,
) -> None:
    # Gold is event identifiers whatever the chunk unit is, so a window that matched has to name
    # every event inside it or those events can never be recalled.
    arm = Bm25Arm(dependencies_of(protocol), {"chunk_unit": ChunkUnit.FIXED_LINE_WINDOW.value})
    arm.index(SLICE)

    result = arm.retrieve(asking("cron"), depth=10)

    assert set(result.ranked_event_ids) == {"e1", "e2", "e3", "e4"}


def test_its_options_reach_the_index_it_builds(protocol: ProtocolConstants) -> None:
    seen: list[Mapping[str, ProtocolValue]] = []
    dependencies = dependencies_of(protocol)

    def recording(options: Mapping[str, ProtocolValue]) -> LexicalIndex:
        seen.append(options)
        return Bm25sLexicalIndex(Bm25sOptions.from_arm_options(protocol, options), SystemClock())

    Bm25Arm(replace(dependencies, new_lexical_index=recording), {"k1": 2.0, "b": 0.3}).index(SLICE)

    assert seen == [{"k1": 2.0, "b": 0.3}]


def test_retrieving_before_indexing_says_so(protocol: ProtocolConstants) -> None:
    with pytest.raises(IndexBuildError, match="before index"):
        Bm25Arm(dependencies_of(protocol), {}).retrieve(asking("alice"), depth=5)


def test_a_sweep_axis_set_to_something_that_is_not_a_choice_is_refused(
    protocol: ProtocolConstants,
) -> None:
    with pytest.raises(InvalidConfigurationError, match="chunk_unit"):
        Bm25Arm(dependencies_of(protocol), {"chunk_unit": "per_paragraph"})
