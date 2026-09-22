"""A deterministic stand-in for the cross-encoder, so A4 is testable with no torch present.

It scores a candidate by how much of the query it repeats, which is enough to check that A4 pools
wide, reranks, and cuts to the class depth. What a real cross-encoder is for - reading query and
document jointly rather than as two independent embeddings - is exactly what this cannot fake, so
any test of reranking quality belongs on the box against the real model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.retrieval import IndexedDocument, ScoredDocument

MODEL_ID = "fake-overlap-reranker"


class FakeReranker:
    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        """Takes the arm's options and ignores them: none of them change what this one does."""

    @property
    def model_id(self) -> str:
        return MODEL_ID

    def rerank(
        self, query_text: str, candidates: Sequence[IndexedDocument], depth: int
    ) -> tuple[ScoredDocument, ...]:
        wanted = set(query_text.lower().split())
        scored = [
            ScoredDocument(
                document_id=candidate.document_id,
                score=float(len(wanted & set(candidate.text.lower().split()))),
            )
            for candidate in candidates
        ]
        # Ties broken by identifier so a ranking never depends on the order the pool arrived in.
        scored.sort(key=lambda hit: (-hit.score, hit.document_id))
        return tuple(scored[:depth])
