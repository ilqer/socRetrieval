"""A3 and A4: the two arms that run both legs (protocol `fusion.*`, `rerank.*`).

A3 fuses a lexical and a dense ranking into one. A4 is A3 with a cross-encoder on the end, which
is why they share a file and a base: "retrieve wide, rerank narrow" is one extra stage, not a
different arm, and writing it twice would let the two drift on everything the stage is not.

Both index the same `RenderedRung` A1 and A2 index, so the only difference between the four arms
remains what they build over it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import EmbeddingModel, LexicalIndex, Retriever, VectorIndex
from bakeoff.domain.chunking import ChunkingOptions, ChunkUnit
from bakeoff.domain.dense_queries import instructed_classes, prefix_for
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.fusion import FusionOptions, fuse
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import FieldStyle, RenderedRung, RenderProfile, TemplateUse
from bakeoff.domain.retrieval import (
    IndexedDocument,
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    ScoredDocument,
    event_ranking_from_documents,
)

HYBRID_ARM_ID = "a3_hybrid"
RERANK_ARM_ID = "a4_rerank"


class HybridArm:
    """A3. Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(
        self, arm_id: str, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
        protocol = dependencies.protocol
        self._arm_id = arm_id
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._new_lexical_index = dependencies.new_lexical_index
        self._new_vector_index = dependencies.new_vector_index
        self._model: EmbeddingModel = dependencies.new_embedding_model(options)
        self._options = dict(options)
        self._fusion = FusionOptions.from_arm_options(protocol, options)
        self._render_profile = RenderProfile.from_protocol(
            protocol,
            field_style=_choice(options, "event_rendering", FieldStyle),
            template_use=_choice(options, "template_use", TemplateUse),
        )
        self._chunking = ChunkingOptions.from_protocol(
            protocol, unit=_choice(options, "chunk_unit", ChunkUnit)
        )
        self._instructed_classes = instructed_classes(protocol, options)
        self._lexical: LexicalIndex | None = None
        self._vectors: VectorIndex | None = None
        self._rung = RenderedRung.of((), self._render_profile, self._chunking)

    @property
    def arm_id(self) -> str:
        return self._arm_id

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Both legs over one rendering of the rung, so neither sees a document the other cannot."""
        events = tuple(self._event_store.read(corpus_slice))
        self._rung = RenderedRung.of(events, self._render_profile, self._chunking)
        _refuse_an_empty_rung(self._arm_id, self._rung, corpus_slice)
        self._lexical = self._new_lexical_index(self._options)
        self._vectors = self._new_vector_index(self._options)
        lexical_statistics = self._lexical.build(self._rung.indexed_documents())
        embedded = self._model.embed_documents(self._rung.texts)
        started_seconds = self._clock.monotonic_seconds()
        vector_statistics = self._vectors.build(self._rung.document_ids, embedded.vectors)
        vector_build_seconds = self._clock.monotonic_seconds() - started_seconds
        # One arm, one index, as far as the results table is concerned: the two legs are part of
        # what A3 is, so their cost is reported together rather than as two half-arms. The dense
        # leg's cost is its embedding (`DocumentEmbeddings`), charged even when remembered.
        return IndexStatistics(
            document_count=lexical_statistics.document_count,
            build_seconds=lexical_statistics.build_seconds
            + embedded.embedding_seconds
            + vector_build_seconds,
            size_bytes=lexical_statistics.size_bytes + vector_statistics.size_bytes,
        )

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        self._built_indexes()
        started_at = self._clock.monotonic_seconds()
        documents = self._ranked_documents(query, depth)
        ranked = event_ranking_from_documents(documents, self._rung.event_ids_by_document)[:depth]
        elapsed_seconds = self._clock.monotonic_seconds() - started_at
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=self._arm_id,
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

    def _ranked_documents(self, query: EvaluationQuery, depth: int) -> tuple[ScoredDocument, ...]:
        """A3 stops at the fusion. Each leg is searched to the depth the caller asked for: no
        source gives a pool size for fusion, and inventing one would be a sweep axis nobody set."""
        return self._fused(query, depth)

    def _fused(self, query: EvaluationQuery, depth: int) -> tuple[ScoredDocument, ...]:
        lexical, vectors = self._built_indexes()
        vector = self._model.embed_query(
            query.text, prefix_for(query.query_class, self._instructed_classes)
        )
        return fuse(lexical.search(query.text, depth), vectors.search(vector, depth), self._fusion)

    def _built_indexes(self) -> tuple[LexicalIndex, VectorIndex]:
        if self._lexical is None or self._vectors is None:
            raise IndexBuildError(
                f"{self._arm_id}: retrieve before index; there is nothing to search"
            )
        return self._lexical, self._vectors

    def _configuration_digest(self) -> str:
        return canonical_digest(
            {
                "arm_id": self._arm_id,
                "model_id": self._model.model_id,
                "fusion": self._fusion.method.value,
                "options": self._options,
            }
        )[:12]


class RerankArm(HybridArm):
    """A4: A3's fusion, then a cross-encoder over the pool it produced.

    The pool is `rerank.candidate_pool_size` wide whatever depth the caller asked for, because
    below about fifty the reranker never sees the gold item at all (protocol §3 r20). Reranking a
    list already cut to five would measure the cut, not the reranker.
    """

    def __init__(
        self, arm_id: str, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
        super().__init__(arm_id, dependencies, options)
        self._reranker = dependencies.new_reranker(options)
        self._pool_size = dependencies.protocol.require_integer("rerank.candidate_pool_size")

    def _ranked_documents(self, query: EvaluationQuery, depth: int) -> tuple[ScoredDocument, ...]:
        pooled = self._fused(query, max(self._pool_size, depth))
        return self._reranker.rerank(query.text, self._candidates(pooled), depth)

    def _candidates(self, pooled: Sequence[ScoredDocument]) -> list[IndexedDocument]:
        """The cross-encoder reads text, so the pool's identifiers are resolved back to it."""
        text_by_id = {document.document_id: document.text for document in self._rung.documents}
        return [
            IndexedDocument(document_id=hit.document_id, text=text_by_id[hit.document_id])
            for hit in pooled
            if hit.document_id in text_by_id
        ]

    def _configuration_digest(self) -> str:
        return canonical_digest(
            {
                "arm_id": self._arm_id,
                "model_id": self._model.model_id,
                "reranker_id": self._reranker.model_id,
                "fusion": self._fusion.method.value,
                "options": self._options,
            }
        )[:12]


@register_arm(HYBRID_ARM_ID)
def build_hybrid_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return HybridArm(HYBRID_ARM_ID, dependencies, options)


@register_arm(RERANK_ARM_ID)
def build_rerank_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return RerankArm(RERANK_ARM_ID, dependencies, options)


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


def _choice[Choice: ChunkUnit | FieldStyle | TemplateUse](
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
