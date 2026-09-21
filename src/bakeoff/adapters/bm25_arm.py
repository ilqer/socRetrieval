"""A1: BM25 over the rendered documents. One file and one registry line (ARCHITECTURE 6.4).

The arm is deliberately thin. Everything that decides what it measures lives somewhere shared and
sweepable: the chunk unit and render profile come from `domain/{chunking,rendering}.py`, the terms
from `domain/lexical_tokenising.py`, and BM25 itself from whatever `new_lexical_index` builds. What
is left here is the wiring, which is the point of the Open/Closed gate.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import LexicalIndex, Retriever
from bakeoff.domain.chunking import ChunkingOptions, ChunkUnit
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import (
    FieldStyle,
    RenderProfile,
    TemplateUse,
    render_documents,
    render_event,
)
from bakeoff.domain.retrieval import (
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    event_ranking_from_documents,
)

ARM_ID = "a1_bm25"


class Bm25Arm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(
        self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
        protocol = dependencies.protocol
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._new_lexical_index = dependencies.new_lexical_index
        self._options = dict(options)
        self._render_profile = RenderProfile.from_protocol(
            protocol,
            field_style=_choice(options, "event_rendering", FieldStyle),
            template_use=_choice(options, "template_use", TemplateUse),
        )
        self._chunking = ChunkingOptions.from_protocol(
            protocol, unit=_choice(options, "chunk_unit", ChunkUnit)
        )
        self._index: LexicalIndex | None = None
        self._event_ids_by_document: dict[str, tuple[str, ...]] = {}
        self._rendered_text_by_event_id: dict[str, str] = {}

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Reads the rung, renders it into documents, and builds a fresh index over them."""
        events = tuple(self._event_store.read(corpus_slice))
        documents = render_documents(events, self._render_profile, self._chunking)
        self._event_ids_by_document = {
            document.document_id: document.event_ids for document in documents
        }
        # Kept per event, not per document: the evidence block cites events, and a chunk covering
        # forty of them would otherwise hand the generator the same forty lines forty times.
        self._rendered_text_by_event_id = {
            event.event_id: render_event(event, self._render_profile) for event in events
        }
        self._index = self._new_lexical_index(self._options)
        return self._index.build([document.as_indexed_document() for document in documents])

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        if self._index is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is nothing to search")
        started_at = self._clock.monotonic_seconds()
        scored_documents = self._index.search(query.text, depth)
        # Documents expand into events first and are cut to depth afterwards: cutting before the
        # expansion would drop events that a chunk near the boundary legitimately reaches.
        ranked = event_ranking_from_documents(scored_documents, self._event_ids_by_document)[:depth]
        elapsed_seconds = self._clock.monotonic_seconds() - started_at
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=scored.event_id,
                    rendered_text=self._rendered_text_by_event_id.get(scored.event_id, ""),
                    score=scored.score,
                    rank=rank,
                )
                for rank, scored in enumerate(ranked, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=self._configuration_digest(),
        )

    def _configuration_digest(self) -> str:
        """What produced this list, stamped on it. The run's own hash is the sink's business."""
        return canonical_digest({"arm_id": ARM_ID, "options": self._options})[:12]


@register_arm(ARM_ID)
def build_bm25_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return Bm25Arm(dependencies, options)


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
