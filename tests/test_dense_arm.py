"""A2 end to end: a rung in the store, a query in, a ranked list of event ids out.

Through the fake embedding model rather than a real one. What A2 is actually for — matching a
query to an event that shares no term with it — is exactly what no fake can stand in for, and
those measurements belong on the box. What is testable here is the wiring: that the rung is
embedded, that the search is exact, that documents expand into events, and that the instruction
prefix follows `dense.query_instruction_prefix` per class.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pytest

from bakeoff.adapters.dense_arm import ARM_ID, DenseArm
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, build_arm, is_registered
from bakeoff.domain.dense_queries import QUERY_INSTRUCTION_PREFIX
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from event_builders import make_event
from fake_embedding_model import SECONDS_PER_DOCUMENT, FakeEmbeddingModel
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


class RecordingEmbeddingModel(FakeEmbeddingModel):
    """The fake, with the query it was asked to embed kept so a test can read it back."""

    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        super().__init__(_options)
        self.queries_asked: list[str] = []

    def embed_query(self, text: str, instruction_prefix: str | None) -> np.ndarray:
        self.queries_asked.append(text if instruction_prefix is None else instruction_prefix + text)
        return super().embed_query(text, instruction_prefix)


def dependencies_of(
    protocol: ProtocolConstants, model: FakeEmbeddingModel | None = None
) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return ArmDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_lexical_index=lambda _options: (_ for _ in ()).throw(
            AssertionError("A2 builds no lexical index")
        ),
        new_vector_index=lambda _options: NumpyVectorIndex(),
        new_embedding_model=lambda _options: model or FakeEmbeddingModel(),
        new_reranker=FakeReranker,
        new_token_counter=FakeTokenCounter,
    )


def asking(text: str, query_class: QueryClass = QueryClass.POINT_LOOKUP) -> EvaluationQuery:
    query = make_query("q1", corpus_id="fixture", minimum_rung=12, query_class=query_class)
    return replace(query, text=text)


def test_the_arm_is_registered_under_its_identifier() -> None:
    assert is_registered(ARM_ID)


def test_the_registry_builds_it_from_an_identifier_and_options(
    protocol: ProtocolConstants,
) -> None:
    arm = build_arm(ARM_ID, dependencies_of(protocol), {})

    assert arm.arm_id == ARM_ID


def test_the_rung_is_embedded_and_the_nearest_document_ranks_first(
    protocol: ProtocolConstants,
) -> None:
    arm = DenseArm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("cron session opened"), depth=4)

    assert result.ranked_event_ids[0] == "e3"
    assert result.arm_id == ARM_ID


def test_every_event_of_the_rung_can_be_reached(protocol: ProtocolConstants) -> None:
    """Exact flat search scores every document, so nothing is unreachable by construction."""
    arm = DenseArm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("sudo systemctl restart nginx"), depth=4)

    assert set(result.ranked_event_ids) == {"e1", "e2", "e3", "e4"}


def test_the_evidence_carries_the_rendered_event_rather_than_its_chunk(
    protocol: ProtocolConstants,
) -> None:
    arm = DenseArm(dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(asking("cron session opened"), depth=1)

    assert "cron session opened" in result.evidence[0].rendered_text
    assert "nginx" not in result.evidence[0].rendered_text


def test_a_precedent_query_is_sent_with_the_instruction_the_protocol_turns_on(
    protocol: ProtocolConstants,
) -> None:
    # dense.query_instruction_prefix names PRECEDENT true, POINT_LOOKUP and CHAIN false.
    model = RecordingEmbeddingModel()
    arm = DenseArm(dependencies_of(protocol, model), {})
    arm.index(SLICE)

    arm.retrieve(asking("brute force", QueryClass.PRECEDENT), depth=2)

    assert model.queries_asked == [f"{QUERY_INSTRUCTION_PREFIX}brute force"]


def test_a_point_lookup_is_sent_without_one(protocol: ProtocolConstants) -> None:
    model = RecordingEmbeddingModel()
    arm = DenseArm(dependencies_of(protocol, model), {})
    arm.index(SLICE)

    arm.retrieve(asking("10.0.0.1", QueryClass.POINT_LOOKUP), depth=2)

    assert model.queries_asked == ["10.0.0.1"]


def test_the_sweep_can_turn_the_instruction_on_for_every_class(
    protocol: ProtocolConstants,
) -> None:
    model = RecordingEmbeddingModel()
    arm = DenseArm(dependencies_of(protocol, model), {"query_instruction_prefix": True})
    arm.index(SLICE)

    arm.retrieve(asking("10.0.0.1", QueryClass.POINT_LOOKUP), depth=2)

    assert model.queries_asked == [f"{QUERY_INSTRUCTION_PREFIX}10.0.0.1"]


def test_retrieving_before_indexing_has_nothing_to_search(protocol: ProtocolConstants) -> None:
    with pytest.raises(IndexBuildError, match="retrieve before index"):
        DenseArm(dependencies_of(protocol), {}).retrieve(asking("anything"), depth=1)


def test_the_list_is_cut_to_the_depth_asked_for(protocol: ProtocolConstants) -> None:
    arm = DenseArm(dependencies_of(protocol), {})
    arm.index(SLICE)

    assert len(arm.retrieve(asking("password"), depth=2).evidence) == 2


def test_the_configuration_digest_moves_with_the_model(protocol: ProtocolConstants) -> None:
    """Two runs of A2 with different models are two configurations, not one repeated."""
    arm = DenseArm(dependencies_of(protocol), {})
    arm.index(SLICE)
    other = DenseArm(dependencies_of(protocol), {"embedding_model": "another"})
    other.index(SLICE)

    first = arm.retrieve(asking("password"), depth=1).config_hash
    second = other.retrieve(asking("password"), depth=1).config_hash

    assert first != second


def test_a_rung_with_no_events_is_refused_rather_than_failing_inside_numpy(
    protocol: ProtocolConstants,
) -> None:
    # An empty rung means the slice was never built. It used to reach numpy as a 1-D array and
    # die with an AxisError, which names neither the arm nor the slice.
    empty = CorpusSlice(
        corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=0
    )
    store = InMemoryEventStore()
    store.write(empty, ())
    dependencies = replace(dependencies_of(protocol), event_store=store)

    with pytest.raises(IndexBuildError, match="holds no events"):
        DenseArm(dependencies, {}).index(empty)


# e2 says what the query asks for only after its first WINDOW_WORDS words, which is where the
# fake, like a real model, stops reading.
LONG_TAIL = " ".join(["zebracorn quokka narwhal"] * 5)
LONG_EVENTS = (
    make_event("e1", "09:00:00", user="alice", message="accepted password"),
    make_event("e2", "09:01:00", user="bob", message=" ".join(["filler"] * 70) + " " + LONG_TAIL),
    make_event("e3", "09:02:00", user="root", message="cron session opened"),
)
LONG_SLICE = replace(SLICE, manifest_hash="long", event_count=len(LONG_EVENTS))


def over_long_events(protocol: ProtocolConstants) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(LONG_SLICE, LONG_EVENTS)
    return replace(dependencies_of(protocol), event_store=store)


def test_a_term_past_the_model_s_window_is_found_only_when_the_document_is_split(
    protocol: ProtocolConstants,
) -> None:
    truncating = DenseArm(over_long_events(protocol), {})
    truncating.index(LONG_SLICE)
    splitting = DenseArm(over_long_events(protocol), {"long_document_handling": "split_max"})
    splitting.index(LONG_SLICE)

    query = asking("zebracorn quokka narwhal")

    assert splitting.retrieve(query, depth=1).ranked_event_ids == ("e2",)
    assert truncating.retrieve(query, depth=3).ranked_event_ids[-1] == "e2"


def test_a_split_document_is_ranked_once_however_many_of_its_pieces_match(
    protocol: ProtocolConstants,
) -> None:
    arm = DenseArm(over_long_events(protocol), {"long_document_handling": "split_max"})
    arm.index(LONG_SLICE)

    ranked = arm.retrieve(asking("filler zebracorn"), depth=3).ranked_event_ids

    assert sorted(ranked) == ["e1", "e2", "e3"]


def test_documents_that_fit_are_indexed_the_same_either_way(protocol: ProtocolConstants) -> None:
    truncating = DenseArm(dependencies_of(protocol), {})
    truncating.index(SLICE)
    splitting = DenseArm(dependencies_of(protocol), {"long_document_handling": "split_max"})
    splitting.index(SLICE)

    for text in ("cron session opened", "password", "10.0.0.1"):
        first = truncating.retrieve(asking(text), depth=4).evidence
        second = splitting.retrieve(asking(text), depth=4).evidence
        assert [(item.event_id, item.score) for item in first] == [
            (item.event_id, item.score) for item in second
        ]


def test_a_split_index_counts_documents_and_pays_for_its_pieces(
    protocol: ProtocolConstants,
) -> None:
    truncated = DenseArm(over_long_events(protocol), {}).index(LONG_SLICE)
    split = DenseArm(over_long_events(protocol), {"long_document_handling": "split_max"}).index(
        LONG_SLICE
    )

    assert truncated.document_count == split.document_count == len(LONG_EVENTS)
    assert split.size_bytes > truncated.size_bytes
    assert split.build_seconds > truncated.build_seconds


def test_the_build_is_charged_what_embedding_the_rung_costs(protocol: ProtocolConstants) -> None:
    # The table used to read 0.0 here: the vector index timed only itself, and nothing timed the
    # embedding, which is almost all of what building a dense index costs.
    statistics = DenseArm(dependencies_of(protocol), {}).index(SLICE)

    assert statistics.build_seconds >= SECONDS_PER_DOCUMENT * len(EVENTS)


def test_an_unknown_long_document_handling_is_refused(protocol: ProtocolConstants) -> None:
    with pytest.raises(InvalidConfigurationError, match="long_document_handling"):
        DenseArm(dependencies_of(protocol), {"long_document_handling": "summarise"})
