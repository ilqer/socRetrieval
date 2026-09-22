"""Exact flat cosine search, filling `VectorIndex` (protocol `dense.search_type`).

Every vector is l2-normalised once at build time, so cosine similarity is a dot product and the
whole search is one matrix multiply. `dense.search_type` is `exact_flat` deliberately: an
approximate index has its own recall curve, and P8 keeps that curve out of a measurement that is
supposed to be about the arm.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from bakeoff.domain.errors import IndexBuildError
from bakeoff.domain.retrieval import IndexStatistics, ScoredDocument

type FloatVector = NDArray[np.float32]
type FloatMatrix = NDArray[np.float32]

SIMILARITY_METRIC_THIS_MODULE_IS = "cosine_on_l2_normalised"
SEARCH_TYPE_THIS_MODULE_IS = "exact_flat"


class NumpyVectorIndex:
    """Fills `VectorIndex`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self) -> None:
        self._document_ids: tuple[str, ...] = ()
        self._vectors: FloatMatrix | None = None

    def build(self, document_ids: Sequence[str], vectors: FloatMatrix) -> IndexStatistics:
        if len(document_ids) != len(vectors):
            raise IndexBuildError(
                f"{len(document_ids)} identifiers for {len(vectors)} vectors; a ranking would "
                "name the wrong document"
            )
        self._document_ids = tuple(document_ids)
        self._vectors = _normalised(vectors)
        return IndexStatistics(
            document_count=len(self._document_ids),
            build_seconds=0.0,
            size_bytes=int(self._vectors.nbytes),
        )

    def search(self, query_vector: FloatVector, depth: int) -> tuple[ScoredDocument, ...]:
        if self._vectors is None:
            raise IndexBuildError("search before build; there is nothing to search")
        similarities = self._vectors @ _normalised(query_vector.reshape(1, -1))[0]
        scored = [
            ScoredDocument(document_id=document_id, score=float(similarity))
            for document_id, similarity in zip(self._document_ids, similarities, strict=True)
        ]
        # Ties broken by identifier so a ranking never depends on insertion order.
        scored.sort(key=lambda hit: (-hit.score, hit.document_id))
        return tuple(scored[:depth])


def _normalised(vectors: FloatMatrix) -> FloatMatrix:
    """Unit length per row. A zero row has no direction, so its cosine is undefined, not zero."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if bool(np.any(lengths == 0.0)):
        raise IndexBuildError("a zero vector has no direction to compare against")
    return np.asarray(vectors / lengths, dtype=np.float32)
