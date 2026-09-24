"""A2: dense retrieval over the same rendered documents A1 indexes (protocol `dense.*`).

Thin for the same reason A1 is. What the arm decides is nothing: the chunk unit and render profile
come from `domain/{chunking,rendering}.py`, the vectors from whatever `new_embedding_model`
returns, and the search from whatever `new_vector_index` builds. Swapping A1's index for this one
is the entire difference between the two arms, which is what makes their comparison a measurement
of lexical against dense rather than of two differently written programs.

The one thing A2 adds is what to do with a document longer than its model's input window
(`dense.long_document_handling`). A session window at the 100k rung runs to a million tokens,
and the model reads only its first 32,768: `truncate` accepts that, `split_max` cuts the document
into window-sized pieces and lets it score as its best piece, after MaxP (Dai and Callan, 2019).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import EmbeddingModel, Retriever, VectorIndex
from bakeoff.domain.chunking import ChunkingOptions, ChunkUnit
from bakeoff.domain.dense_queries import instructed_classes, prefix_for
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import FieldStyle, RenderedRung, RenderProfile, TemplateUse
from bakeoff.domain.retrieval import (
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    ScoredDocument,
    event_ranking_from_documents,
)

ARM_ID = "a2_dense"


class LongDocumentHandling(Enum):
    """What A2 does with a document longer than its model's input window."""

    TRUNCATE = "truncate"
    SPLIT_MAX = "split_max"


class DenseArm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        protocol = dependencies.protocol
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._new_vector_index = dependencies.new_vector_index
        # Built once, not per rung: a model holds no rung's documents, and loading one per rung
        # would reload weights between every measurement in the sweep.
        self._model: EmbeddingModel = dependencies.new_embedding_model(options)
        self._options = dict(options)
        self._render_profile = RenderProfile.from_protocol(
            protocol,
            field_style=_choice(options, "event_rendering", FieldStyle),
            template_use=_choice(options, "template_use", TemplateUse),
        )
        self._chunking = ChunkingOptions.from_protocol(
            protocol, unit=_choice(options, "chunk_unit", ChunkUnit)
        )
        self._instructed_classes = instructed_classes(protocol, options)
        self._long_documents = _choice(
            options, "long_document_handling", LongDocumentHandling
        ) or LongDocumentHandling(protocol.require_text("dense.long_document_handling"))
        self._index: VectorIndex | None = None
        self._document_of_piece: dict[str, str] = {}
        self._rung = RenderedRung.of((), self._render_profile, self._chunking)

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Reads the rung, renders it into documents, embeds them, and builds a fresh index.

        The build is charged the embedding's own cost (`DocumentEmbeddings`) plus the time spent
        cutting pieces and building the index, so a remembered vector costs what a fresh one did.
        """
        events = tuple(self._event_store.read(corpus_slice))
        self._rung = RenderedRung.of(events, self._render_profile, self._chunking)
        _refuse_an_empty_rung(ARM_ID, self._rung, corpus_slice)
        started_seconds = self._clock.monotonic_seconds()
        piece_ids, piece_texts = self._pieces_to_embed()
        cutting_seconds = self._clock.monotonic_seconds() - started_seconds
        embedded = self._model.embed_documents(piece_texts)
        started_seconds = self._clock.monotonic_seconds()
        self._index = self._new_vector_index(self._options)
        statistics = self._index.build(piece_ids, embedded.vectors)
        building_seconds = self._clock.monotonic_seconds() - started_seconds
        return IndexStatistics(
            document_count=len(self._rung.document_ids),
            build_seconds=cutting_seconds + embedded.embedding_seconds + building_seconds,
            size_bytes=statistics.size_bytes,
        )

    def _pieces_to_embed(self) -> tuple[list[str], list[str]]:
        """What the index holds: each document whole, or cut into window-sized pieces.

        A document that fits keeps its own identifier either way, so `truncate` indexes exactly
        what it always did and `split_max` differs only on the documents that do not fit.
        """
        document_ids = self._rung.document_ids
        texts = self._rung.texts
        if self._long_documents is LongDocumentHandling.TRUNCATE:
            self._document_of_piece = {document_id: document_id for document_id in document_ids}
            return document_ids, texts
        piece_ids: list[str] = []
        piece_texts: list[str] = []
        document_of_piece: dict[str, str] = {}
        cut = self._model.pieces_within_window(texts)
        for document_id, pieces in zip(document_ids, cut, strict=True):
            for number, piece in enumerate(pieces):
                piece_id = document_id if len(pieces) == 1 else f"{document_id}#piece-{number}"
                piece_ids.append(piece_id)
                piece_texts.append(piece)
                document_of_piece[piece_id] = document_id
        if len(document_of_piece) != len(piece_ids):
            raise IndexBuildError(
                f"{ARM_ID}: a piece identifier collides with a document identifier; a ranking "
                "would credit the wrong document"
            )
        self._document_of_piece = document_of_piece
        return piece_ids, piece_texts

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        if self._index is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is nothing to search")
        started_at = self._clock.monotonic_seconds()
        vector = self._model.embed_query(
            query.text, prefix_for(query.query_class, self._instructed_classes)
        )
        # Deep enough that `depth` distinct documents survive when several pieces of one document
        # rank above them; with no document cut, it is `depth` itself.
        extra_piece_count = len(self._document_of_piece) - len(self._rung.document_ids)
        scored_documents = _best_piece_per_document(
            self._index.search(vector, depth + extra_piece_count), self._document_of_piece
        )[:depth]
        # Documents expand into events first and are cut to depth afterwards, as in A1: cutting
        # before the expansion would drop events a chunk near the boundary legitimately reaches.
        expanded = event_ranking_from_documents(scored_documents, self._rung.event_ids_by_document)
        ranked = expanded[:depth]
        elapsed_seconds = self._clock.monotonic_seconds() - started_at
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=scored.event_id,
                    rendered_text=self._rung.text_of(scored.event_id),
                    score=scored.score,
                    rank=rank,
                )
                for rank, scored in enumerate(ranked, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=self._configuration_digest(),
        )

    def _configuration_digest(self) -> str:
        return canonical_digest(
            {"arm_id": ARM_ID, "model_id": self._model.model_id, "options": self._options}
        )[:12]


@register_arm(ARM_ID)
def build_dense_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return DenseArm(dependencies, options)


def _refuse_an_empty_rung(arm_id: str, rung: RenderedRung, corpus_slice: CorpusSlice) -> None:
    """A rung with nothing in it was never built, and the embedder cannot say so.

    An empty list of texts embeds to an array with no second dimension, which the vector index
    reports as a numpy axis error naming neither the arm nor the slice.
    """
    if rung.is_empty:
        raise IndexBuildError(
            f"{arm_id}: {corpus_slice.corpus_id} at rung {corpus_slice.rung_size} holds no "
            "events, so there is nothing to index; the slice was never built"
        )


def _best_piece_per_document(
    scored_pieces: Sequence[ScoredDocument], document_of_piece: Mapping[str, str]
) -> tuple[ScoredDocument, ...]:
    """A document scores as its best piece, which is the first of its pieces in a sorted ranking."""
    seen: set[str] = set()
    best: list[ScoredDocument] = []
    for piece in scored_pieces:
        document_id = document_of_piece[piece.document_id]
        if document_id not in seen:
            seen.add(document_id)
            best.append(ScoredDocument(document_id=document_id, score=piece.score))
    return tuple(best)


def _choice[Choice: ChunkUnit | FieldStyle | TemplateUse | LongDocumentHandling](
    options: Mapping[str, ProtocolValue], name: str, choices: type[Choice]
) -> Choice | None:
    """One sweep axis read off the arm's options, or None to take the protocol's own value."""
    value = options.get(name)
    if value is None:
        return None
    try:
        return choices(value)
    except ValueError as unknown:
        raise InvalidConfigurationError(
            f"{name}={value!r} is not one of {[choice.value for choice in choices]}"
        ) from unknown
