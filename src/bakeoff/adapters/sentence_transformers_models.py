"""The real dense stack: an embedding model and a cross-encoder, both from `sentence-transformers`.

Imported inside the factories rather than at module scope. The package pulls in torch, the laptop
that writes this code has no GPU and no need of it, and `--all-groups` does not install an extra:
the box runs `uv sync --all-extras` and everything else stays torch-free. An arm that never asks
for a model never imports one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from bakeoff.application.ports import Clock, DocumentEmbeddings
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.retrieval import IndexedDocument, ScoredDocument

type FloatVector = NDArray[np.float32]
type FloatMatrix = NDArray[np.float32]

MISSING_EXTRA = (
    "the dense extra is not installed: run `uv sync --all-extras` on a box with a GPU. "
    "`--all-groups` installs dependency groups and never an optional extra"
)

ENCODE_BATCH_PADDED_TOKENS: Final = 32_768
"""How many padded tokens one encode batch may hold. Batching changes memory, never the vectors.

The library's default is 32 documents per batch whatever their length. On the 16 GB card that
asked for ~28 GiB on the 1k rung's session windows and died; four 8k-token documents peak at
5.3 GiB and one 32k-token document at 5.2 GiB, so this budget leaves room on the card. A run that
shares the card with a served generator (mode E) passes a smaller budget: at 8,192 padded tokens
batches of events or 25-line windows peak at 2.2 GiB instead of 5.3 GiB, and run no slower."""

MATRYOSHKA_MODEL_PREFIXES: Final = ("Qwen/Qwen3-Embedding-",)
"""Families trained so that a vector's leading dimensions are a vector on their own (MRL), which
their model cards say of any width from 32 up. Only these are cut to `dense.vector_dimensions`:
the protocol pins the width at 1,024, and Qwen3-Embedding-4B returns 2,560. Cutting any other
model's vector would keep the first 1,024 numbers of something never trained to mean anything at
that width, so another model of the wrong width is still refused as a wrong model. The index
normalises every vector, so a cut vector needs no rescaling here."""

PIECE_MARGIN_TOKENS: Final = 8
"""Headroom under the window when cutting pieces. A piece is cut as token ids and decoded back to
text, and re-tokenising the decoded text can come out a few tokens longer than the cut."""


class SentenceTransformerEmbeddingModel:
    """Fills `EmbeddingModel` (protocol `dense.embedding_model`, `dense.vector_dimensions`).

    A text longer than the model's `max_seq_length` is truncated by the library, silently; an arm
    that wants the rest cuts it first with `pieces_within_window` (`dense.long_document_handling`).
    """

    def __init__(
        self,
        model_id: str,
        dimensions: int,
        clock: Clock,
        encode_batch_padded_tokens: int = ENCODE_BATCH_PADDED_TOKENS,
    ) -> None:
        if encode_batch_padded_tokens < 1:
            raise InvalidConfigurationError("an encode batch holds at least one padded token")
        self._model_id = model_id
        self._dimensions = dimensions
        self._clock = clock
        self._encode_batch_padded_tokens = encode_batch_padded_tokens
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> DocumentEmbeddings:
        """Timed from after the weights load: loading is paid once per process, not per index."""
        vectors = np.zeros((len(texts), self._dimensions), dtype=np.float32)
        if not texts:
            return DocumentEmbeddings(vectors=vectors, embedding_seconds=0.0)
        model = self._loaded()
        started_seconds = self._clock.monotonic_seconds()
        token_counts = [
            len(ids)
            for ids in model.tokenizer(
                list(texts), truncation=True, max_length=model.max_seq_length
            )["input_ids"]
        ]
        for positions in batches_within_token_budget(
            token_counts, self._encode_batch_padded_tokens
        ):
            encoded = model.encode(
                [texts[position] for position in positions],
                batch_size=len(positions),
                convert_to_numpy=True,
            )
            vectors[positions] = self._checked(np.asarray(encoded, dtype=np.float32))
        return DocumentEmbeddings(
            vectors=vectors, embedding_seconds=self._clock.monotonic_seconds() - started_seconds
        )

    def pieces_within_window(self, texts: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        if not texts:
            return ()
        model = self._loaded()
        tokenizer = model.tokenizer
        special_token_count = len(tokenizer("")["input_ids"])
        window = model.max_seq_length - special_token_count - PIECE_MARGIN_TOKENS
        pieces: list[tuple[str, ...]] = []
        for text, ids in zip(
            texts, tokenizer(list(texts), add_special_tokens=False)["input_ids"], strict=True
        ):
            if len(ids) <= window:
                pieces.append((text,))
                continue
            pieces.append(
                tuple(
                    tokenizer.decode(ids[start : start + window])
                    for start in range(0, len(ids), window)
                )
            )
        return tuple(pieces)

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
            self._model = _sentence_transformer(
                self._model_id, truncate_dim=cut_width(self._model_id, self._dimensions)
            )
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


def batches_within_token_budget(token_counts: Sequence[int], budget: int) -> list[list[int]]:
    """Document positions grouped longest first, each batch's padded size within the budget.

    A batch pads every member to its longest, so its size is its count times its first member's
    length. A document longer than the whole budget goes alone: it has to be embedded somehow.
    """
    batches: list[list[int]] = []
    longest_first = sorted(range(len(token_counts)), key=lambda at: (-token_counts[at], at))
    for position in longest_first:
        if batches and (len(batches[-1]) + 1) * token_counts[batches[-1][0]] <= budget:
            batches[-1].append(position)
        else:
            batches.append([position])
    return batches


def cut_width(model_id: str, dimensions: int) -> int | None:
    """The width a model's vectors are cut to, or None to take them whole."""
    return dimensions if model_id.startswith(MATRYOSHKA_MODEL_PREFIXES) else None


def _sentence_transformer(model_id: str, truncate_dim: int | None) -> Any:
    try:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    return SentenceTransformer(model_id, truncate_dim=truncate_dim)


def _cross_encoder(model_id: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder  # noqa: PLC0415
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    return CrossEncoder(model_id)
