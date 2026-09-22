"""The real dense stack: an embedding model and a cross-encoder, both from `sentence-transformers`.

Imported inside the factories rather than at module scope. The package pulls in torch, the laptop
that writes this code has no GPU and no need of it, and `--all-groups` does not install an extra:
the box runs `uv sync --all-extras` and everything else stays torch-free. An arm that never asks
for a model never imports one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.retrieval import IndexedDocument, ScoredDocument

type FloatVector = NDArray[np.float32]
type FloatMatrix = NDArray[np.float32]

MISSING_EXTRA = (
    "the dense extra is not installed: run `uv sync --all-extras` on a box with a GPU. "
    "`--all-groups` installs dependency groups and never an optional extra"
)


class SentenceTransformerEmbeddingModel:
    """Fills `EmbeddingModel` (protocol `dense.embedding_model`, `dense.vector_dimensions`)."""

    def __init__(self, model_id: str, dimensions: int) -> None:
        self._model_id = model_id
        self._dimensions = dimensions
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> FloatMatrix:
        encoded = self._loaded().encode(list(texts), convert_to_numpy=True)
        return self._checked(np.asarray(encoded, dtype=np.float32))

    def embed_query(self, text: str, instruction_prefix: str | None) -> FloatVector:
        asked = text if instruction_prefix is None else f"{instruction_prefix}{text}"
        encoded = self._loaded().encode([asked], convert_to_numpy=True)
        return np.asarray(self._checked(np.asarray(encoded, dtype=np.float32))[0], np.float32)

    def _checked(self, vectors: FloatMatrix) -> FloatMatrix:
        """The protocol pins the width, so a model that returns another one is a wrong model."""
        if vectors.shape[1] != self._dimensions:
            raise InvalidConfigurationError(
                f"{self._model_id} returned {vectors.shape[1]} dimensions, "
                f"and dense.vector_dimensions is {self._dimensions}"
            )
        return np.asarray(vectors, dtype=np.float32)

    def _loaded(self) -> Any:
        if self._model is None:
            self._model = _sentence_transformer(self._model_id)
        return self._model


class CrossEncoderReranker:
    """Fills `Reranker` (protocol `rerank.model`)."""

    def __init__(self, model_id: str) -> None:
        self._model_id = model_id
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def rerank(
        self, query_text: str, candidates: Sequence[IndexedDocument], depth: int
    ) -> tuple[ScoredDocument, ...]:
        if not candidates:
            return ()
        scores = self._loaded().predict([(query_text, item.text) for item in candidates])
        scored = [
            ScoredDocument(document_id=candidate.document_id, score=float(score))
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        scored.sort(key=lambda hit: (-hit.score, hit.document_id))
        return tuple(scored[:depth])

    def _loaded(self) -> Any:
        if self._model is None:
            self._model = _cross_encoder(self._model_id)
        return self._model


def _sentence_transformer(model_id: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    return SentenceTransformer(model_id)


def _cross_encoder(model_id: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder  # noqa: PLC0415
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    return CrossEncoder(model_id)
