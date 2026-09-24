"""An embedding model that embeds each distinct document text once per process.

A sweep builds one index per configuration per cell, and most of them embed texts another one
already embedded: the query instruction prefix, the fusion method and weights, and the query class
of the cell all leave the documents untouched. At the 100k rung that repetition was most of an
estimated day of GPU time. The vector for a text depends on the model and the text alone, so it is
remembered.

What is not remembered is the cost. Each text keeps its share of the seconds its first embedding
took, and every later call is charged those seconds again, so `index_build_seconds` still reads
as what building the index costs on this box (see `DocumentEmbeddings`). Queries pass straight
through: their embedding is part of the retrieval latency the table reports.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bakeoff.application.ports import DocumentEmbeddings, EmbeddingModel

type FloatVector = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _Remembered:
    vector: FloatVector
    embedding_seconds: float


class CachedEmbeddingModel:
    """Fills `EmbeddingModel` over another one; one per model for the whole sweep."""

    def __init__(self, inner: EmbeddingModel) -> None:
        self._inner = inner
        self._remembered: dict[bytes, _Remembered] = {}

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    @property
    def remembered_count(self) -> int:
        return len(self._remembered)

    def embed_documents(self, texts: Sequence[str]) -> DocumentEmbeddings:
        keys = [_key_of(text) for text in texts]
        first_position_by_missing_key: dict[bytes, int] = {}
        for position, key in enumerate(keys):
            if key not in self._remembered:
                first_position_by_missing_key.setdefault(key, position)
        if first_position_by_missing_key:
            self._remember(
                [texts[position] for position in first_position_by_missing_key.values()],
                list(first_position_by_missing_key),
            )
        if not keys:
            vectors = np.zeros((0, self.dimensions), dtype=np.float32)
        else:
            vectors = np.stack([self._remembered[key].vector for key in keys])
        return DocumentEmbeddings(
            vectors=vectors,
            embedding_seconds=sum(self._remembered[key].embedding_seconds for key in keys),
        )

    def embed_query(self, text: str, instruction_prefix: str | None) -> FloatVector:
        return self._inner.embed_query(text, instruction_prefix)

    def pieces_within_window(self, texts: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        return self._inner.pieces_within_window(texts)

    def _remember(self, texts: list[str], keys: list[bytes]) -> None:
        fresh = self._inner.embed_documents(texts)
        for key, vector, seconds in zip(
            keys, fresh.vectors, _shares_of(fresh.embedding_seconds, texts), strict=True
        ):
            self._remembered[key] = _Remembered(
                vector=np.array(vector, dtype=np.float32), embedding_seconds=seconds
            )


def _shares_of(total_seconds: float, texts: Sequence[str]) -> list[float]:
    """The batch's seconds split by text length, so charging every text of the batch again adds
    back up to exactly what the batch took. Length stands in for tokens: close enough to share a
    measured total, and it never adds or loses a second."""
    lengths = [max(len(text), 1) for text in texts]
    total_length = sum(lengths)
    return [total_seconds * length / total_length for length in lengths]


def _key_of(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
