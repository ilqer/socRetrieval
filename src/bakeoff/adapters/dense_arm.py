"""A2: dense retrieval over the same rendered documents A1 indexes (protocol `dense.*`).

Thin for the same reason A1 is. What the arm decides is nothing: the chunk unit and render profile
come from `domain/{chunking,rendering}.py`, the vectors from whatever `new_embedding_model`
returns, and the search from whatever `new_vector_index` builds. Swapping A1's index for this one
is the entire difference between the two arms, which is what makes their comparison a measurement
of lexical against dense rather than of two differently written programs.
"""

from __future__ import annotations

from collections.abc import Mapping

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
    event_ranking_from_documents,
)

ARM_ID = "a2_dense"

class DenseArm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(
        self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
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
        self._index: VectorIndex | None = None
        self._rung = RenderedRung.of((), self._render_profile, self._chunking)

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Reads the rung, renders it into documents, embeds them, and builds a fresh index."""
        events = tuple(self._event_store.read(corpus_slice))
        self._rung = RenderedRung.of(events, self._render_profile, self._chunking)
        _refuse_an_empty_rung(ARM_ID, self._rung, corpus_slice)
        self._index = self._new_vector_index(self._options)
        vectors = self._model.embed_documents(self._rung.texts)
        return self._index.build(self._rung.document_ids, vectors)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        if self._index is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is nothing to search")
        started_at = self._clock.monotonic_seconds()
        vector = self._model.embed_query(
            query.text, prefix_for(query.query_class, self._instructed_classes)
        )
        scored_documents = self._index.search(vector, depth)
        # Documents expand into events first and are cut to depth afterwards, as in A1: cutting
        # before the expansion would drop events a chunk near the boundary legitimately reaches.
        ranked = event_ranking_from_documents(
            scored_documents, self._rung.event_ids_by_document
        )[:depth]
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


def _refuse_an_empty_rung(
    arm_id: str, rung: RenderedRung, corpus_slice: CorpusSlice
) -> None:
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
