"""A deterministic stand-in for the embedding model, so an arm is testable with no torch present.

It is not a trained model and does not pretend to be: it hashes each token into a fixed number of
dimensions and counts. That gives a real lexical-overlap signal, which is enough to test an arm's
wiring and a fusion's arithmetic. Any test that depends on what an actual embedding knows -
paraphrase, synonymy, the reason A2 exists at all - belongs on the box against the real model.

Deterministic across processes: `hash()` is salted per run, so the digest is used instead.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from bakeoff.application.ports import DocumentEmbeddings
from bakeoff.domain.protocol import ProtocolValue

type FloatVector = NDArray[np.float32]
type FloatMatrix = NDArray[np.float32]

MODEL_ID = "fake-hashing-embedder"
DIMENSIONS = 32
WINDOW_WORDS = 64
SECONDS_PER_DOCUMENT = 0.5


class FakeEmbeddingModel:
    def __init__(self, _options: Mapping[str, ProtocolValue] | None = None) -> None:
        """Takes the arm's options and ignores them: none of them change what this one does."""

    @property
    def model_id(self) -> str:
        return MODEL_ID

    @property
    def dimensions(self) -> int:
        return DIMENSIONS

    def embed_documents(self, texts: Sequence[str]) -> DocumentEmbeddings:
        """Reads only the first `WINDOW_WORDS` of a text, as a real model reads only its window,
        and charges `SECONDS_PER_DOCUMENT` for each, so a test can see the cost reach the table."""
        vectors = np.array(
            [_embed(" ".join(text.split()[:WINDOW_WORDS])) for text in texts], dtype=np.float32
        ).reshape(len(texts), DIMENSIONS)
        return DocumentEmbeddings(
            vectors=vectors, embedding_seconds=SECONDS_PER_DOCUMENT * len(texts)
        )

    def pieces_within_window(self, texts: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        cut: list[tuple[str, ...]] = []
        for text in texts:
            words = text.split()
            if len(words) <= WINDOW_WORDS:
                cut.append((text,))
                continue
            cut.append(
                tuple(
                    " ".join(words[start : start + WINDOW_WORDS])
                    for start in range(0, len(words), WINDOW_WORDS)
                )
            )
        return tuple(cut)

    def embed_query(self, text: str, instruction_prefix: str | None) -> FloatVector:
        """The prefix is embedded with the query, as a real instruction-tuned model reads it."""
        return _embed(text if instruction_prefix is None else f"{instruction_prefix}{text}")


def _embed(text: str) -> FloatVector:
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    for token in text.lower().split():
        vector[_dimension_of(token)] += 1.0
    # Never all zero: `VectorIndex` refuses a vector with no direction, and an empty document is
    # a legitimate thing to index.
    vector[0] += 1.0
    return vector


def _dimension_of(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % DIMENSIONS
