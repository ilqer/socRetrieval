"""The Open/Closed gate, checked mechanically: a new arm is one file plus one registry line."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from bakeoff.application.arm_registry import (
    build_arm,
    is_registered,
    register_arm,
    registered_arm_ids,
)
from bakeoff.application.ports import Retriever
from bakeoff.domain.errors import InvalidConfigurationError, UnknownArmError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult


class PassthroughRetriever:
    """The whole implementation surface a new arm has to cover."""

    def __init__(self, arm_id: str) -> None:
        self._arm_id = arm_id

    @property
    def arm_id(self) -> str:
        return self._arm_id

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        return IndexStatistics(
            document_count=corpus_slice.event_count, build_seconds=0.0, size_bytes=0
        )

    def retrieve(self, query: EvaluationQuery, _depth: int) -> RetrievalResult:
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=self._arm_id,
            evidence=(),
            retrieval_latency_ms=0.0,
            config_hash="test",
        )


def _register_passthrough(arm_id: str) -> None:
    @register_arm(arm_id)
    def build(_protocol: ProtocolConstants, _options: Mapping[str, ProtocolValue]) -> Retriever:
        return PassthroughRetriever(arm_id)


@pytest.mark.usefixtures("empty_arm_registry")
def test_registering_an_arm_makes_it_buildable(protocol: ProtocolConstants) -> None:
    _register_passthrough("a9_passthrough")
    assert is_registered("a9_passthrough")
    assert registered_arm_ids() == ("a9_passthrough",)
    built = build_arm("a9_passthrough", protocol, {})
    assert built.arm_id == "a9_passthrough"


@pytest.mark.usefixtures("empty_arm_registry")
def test_an_unknown_arm_names_what_is_actually_available(protocol: ProtocolConstants) -> None:
    _register_passthrough("a1_bm25")
    with pytest.raises(UnknownArmError, match="a1_bm25"):
        build_arm("a4_rerank", protocol, {})


@pytest.mark.usefixtures("empty_arm_registry")
def test_an_empty_registry_says_so(protocol: ProtocolConstants) -> None:
    with pytest.raises(UnknownArmError, match="nothing yet"):
        build_arm("a1_bm25", protocol, {})


@pytest.mark.usefixtures("empty_arm_registry")
def test_registering_the_same_identifier_twice_is_refused() -> None:
    """Two arms under one key would silently shadow each other and invalidate the comparison."""
    _register_passthrough("a1_bm25")
    with pytest.raises(InvalidConfigurationError, match="already registered"):
        _register_passthrough("a1_bm25")


@pytest.mark.usefixtures("empty_arm_registry")
def test_identifiers_come_back_sorted() -> None:
    for arm_id in ("a3_hybrid", "a1_bm25", "a2_dense"):
        _register_passthrough(arm_id)
    assert registered_arm_ids() == ("a1_bm25", "a2_dense", "a3_hybrid")
