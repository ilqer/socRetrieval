"""An in-memory stand-in for the lexical index, so an arm is testable with no bm25s present.

It is not BM25 and does not pretend to be: it scores by how many of the query's tokens a document
holds. That is enough to test an arm's wiring, and any test that depends on BM25's actual ranking
belongs against the real index instead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.retrieval import IndexedDocument, IndexStatistics, ScoredDocument


class FakeLexicalIndex:
    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        """Takes the arm's options and ignores them: none of them change what this one does."""
        self._documents: tuple[IndexedDocument, ...] = ()

    def build(self, documents: Sequence[IndexedDocument]) -> IndexStatistics:
        self._documents = tuple(documents)
        return IndexStatistics(
            document_count=len(self._documents),
            build_seconds=0.0,
            size_bytes=sum(len(document.text) for document in self._documents),
        )

    def search(self, query_text: str, depth: int) -> tuple[ScoredDocument, ...]:
        wanted = set(query_text.lower().split())
        scored = [
            ScoredDocument(
                document_id=document.document_id,
                score=float(len(wanted & set(document.text.lower().split()))),
            )
            for document in self._documents
        ]
        hits = [hit for hit in scored if hit.score > 0]
        # Ties broken by identifier so a ranking never depends on insertion order.
        hits.sort(key=lambda hit: (-hit.score, hit.document_id))
        return tuple(hits[:depth])
