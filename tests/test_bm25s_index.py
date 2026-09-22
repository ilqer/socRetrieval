"""The real BM25 index, against the behaviour the arm depends on rather than against its numbers.

BM25's exact scores are `bm25s`'s business. What is this project's business is that the terms it
was given survived tokenisation, that a document sharing nothing with the query never enters the
ranked list, and that the index reports what it cost.
"""

from __future__ import annotations

import pytest

from bakeoff.adapters.bm25s_lexical_index import Bm25sLexicalIndex, Bm25sOptions
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.retrieval import IndexedDocument

DOCUMENTS = (
    IndexedDocument("d1", "sshd accepted password for alice from 10.0.0.1"),
    IndexedDocument("d2", "sshd failed password for bob from 10.0.0.2"),
    IndexedDocument("d3", "cron session opened for root"),
    IndexedDocument("d4", "sudo alice /usr/bin/systemctl restart nginx"),
)


def index_of(protocol: ProtocolConstants, **overrides: object) -> Bm25sLexicalIndex:
    options = Bm25sOptions.from_protocol(protocol, **overrides)  # type: ignore[arg-type]
    index = Bm25sLexicalIndex(options, SystemClock())
    index.build(DOCUMENTS)
    return index


def test_an_address_is_findable_as_itself(protocol: ProtocolConstants) -> None:
    # The whole reason the tokeniser preserves `.`: searching the address must not match every
    # document holding the digit 10.
    hits = index_of(protocol).search("10.0.0.1", depth=10)

    assert [hit.document_id for hit in hits] == ["d1"]


def test_documents_sharing_no_term_with_the_query_stay_out_of_the_list(
    protocol: ProtocolConstants,
) -> None:
    # Padding the list to `depth` with zero-score documents would let a gold event sitting in one
    # of them count as a hit the arm never earned.
    hits = index_of(protocol).search("cron", depth=4)

    assert [hit.document_id for hit in hits] == ["d3"]


def test_the_ranked_list_comes_back_best_first(protocol: ProtocolConstants) -> None:
    hits = index_of(protocol).search("alice sudo", depth=4)

    assert [hit.document_id for hit in hits][:2] == ["d4", "d1"]
    assert hits[0].score >= hits[1].score


def test_a_depth_beyond_the_corpus_returns_what_there_is(protocol: ProtocolConstants) -> None:
    """`bm25s` refuses a k larger than the corpus rather than returning fewer results."""
    hits = index_of(protocol).search("sshd", depth=100)

    assert [hit.document_id for hit in hits] == ["d1", "d2"]


def test_a_query_with_no_terms_at_all_retrieves_nothing(protocol: ProtocolConstants) -> None:
    assert index_of(protocol).search("   ", depth=5) == ()


def test_the_index_reports_what_it_holds_and_what_it_cost(protocol: ProtocolConstants) -> None:
    index = Bm25sLexicalIndex(Bm25sOptions.from_protocol(protocol), SystemClock())

    statistics = index.build(DOCUMENTS)

    assert statistics.document_count == len(DOCUMENTS)
    assert statistics.size_bytes > 0
    assert statistics.build_seconds >= 0.0


def test_an_empty_corpus_is_refused_rather_than_scoring_every_query_zero(
    protocol: ProtocolConstants,
) -> None:
    index = Bm25sLexicalIndex(Bm25sOptions.from_protocol(protocol), SystemClock())

    with pytest.raises(IndexBuildError, match="no documents"):
        index.build(())


def test_searching_before_building_says_so(protocol: ProtocolConstants) -> None:
    index = Bm25sLexicalIndex(Bm25sOptions.from_protocol(protocol), SystemClock())

    with pytest.raises(IndexBuildError, match="before build"):
        index.search("alice", depth=5)


def test_the_sweep_axes_are_read_from_the_protocol_and_can_be_overridden(
    protocol: ProtocolConstants,
) -> None:
    from_protocol = Bm25sOptions.from_protocol(protocol)
    swept = Bm25sOptions.from_protocol(protocol, k1=2.0, b=0.3)

    assert from_protocol.k1 == protocol.require_decimal("lexical.k1")
    assert from_protocol.b == protocol.require_decimal("lexical.b")
    assert (swept.k1, swept.b) == (2.0, 0.3)


def test_a_length_normalisation_outside_its_range_is_refused(
    protocol: ProtocolConstants,
) -> None:
    with pytest.raises(InvalidConfigurationError, match="outside"):
        Bm25sOptions.from_protocol(protocol, b=1.5)
