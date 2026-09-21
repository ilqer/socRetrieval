"""Every abstraction in this project. Nothing else defines one.

"Is this an interface?" is answerable by import path rather than by remembering a convention.
These are Protocols, so an adapter implements one without importing it and the dependency arrow
stays pointed inward. Each port exists because a named substitution axis already has more than one
real implementation; see ARCHITECTURE.md section 6.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from bakeoff.domain.events import CorpusSlice, NormalizedEvent, TemplateAssignment
from bakeoff.domain.metrics import RetrievalMetrics, ScoringRequest, VerdictMetrics
from bakeoff.domain.queries import EvaluationQuery, ExpectedOutcome
from bakeoff.domain.retrieval import (
    IndexedDocument,
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    ScoredDocument,
)
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.verdicts import GenerationResult

type FloatVector = NDArray[np.float32]
type FloatMatrix = NDArray[np.float32]


class Clock(Protocol):
    """Substituted so a test is not time-dependent and latency is reproducible."""

    def now_utc(self) -> datetime: ...

    def monotonic_seconds(self) -> float: ...


class CorpusLoader(Protocol):
    """One implementation per corpus format, plus the fixture loader the test suite uses."""

    @property
    def corpus_id(self) -> str: ...

    def load(self, data_root: Path) -> Iterator[NormalizedEvent]: ...


class TemplateMiner(Protocol):
    """Drain3 and a no-op. The with-and-without ablation is the substitution axis."""

    @property
    def configuration_hash(self) -> str: ...

    def mine(self, message: str) -> TemplateAssignment: ...


class EventStore(Protocol):
    """Parquet over DuckDB in production, in-memory in tests."""

    def write(self, corpus_slice: CorpusSlice, events: Iterable[NormalizedEvent]) -> None: ...

    def read(self, corpus_slice: CorpusSlice) -> Iterator[NormalizedEvent]: ...

    def event_count(self, corpus_slice: CorpusSlice) -> int: ...


class LexicalIndex(Protocol):
    """Composed by the BM25, hybrid, rerank and agent arms."""

    def build(self, documents: Sequence[IndexedDocument]) -> IndexStatistics: ...

    def search(self, query_text: str, depth: int) -> tuple[ScoredDocument, ...]: ...


class VectorIndex(Protocol):
    """Exact search only. Approximation would add a recall confound unrelated to the arm."""

    def build(self, document_ids: Sequence[str], vectors: FloatMatrix) -> IndexStatistics: ...

    def search(self, query_vector: FloatVector, depth: int) -> tuple[ScoredDocument, ...]: ...


class EmbeddingModel(Protocol):
    """Swapped across devices and for a deterministic fake in tests."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> FloatMatrix: ...

    def embed_query(self, text: str, instruction_prefix: str | None) -> FloatVector: ...


class Retriever(Protocol):
    """The benchmark itself: seven arms and the controls that produce a ranked list."""

    @property
    def arm_id(self) -> str: ...

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics: ...

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult: ...


class Generator(Protocol):
    """A local server, a manual transcript path, and a deterministic fake."""

    @property
    def provider(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    def generate(
        self, query: EvaluationQuery, evidence: Sequence[RetrievedEvidence]
    ) -> GenerationResult: ...


class RetrievalScorer(Protocol):
    """Mode R. Computed from the ranked list with no generator involved."""

    def score(
        self, results: Sequence[RetrievalResult], request: ScoringRequest
    ) -> RetrievalMetrics: ...


class VerdictScorer(Protocol):
    """Mode E. Deterministic, because no model judges another model."""

    def score(
        self,
        generations: Sequence[GenerationResult],
        expectations: Mapping[str, ExpectedOutcome],
        request: ScoringRequest,
    ) -> VerdictMetrics: ...


class ResultSink(Protocol):
    """Durable in production, in-memory in tests. Commit is atomic: all of it, or none of it."""

    def record_retrieval(
        self, run_configuration: RunConfiguration, metrics: RetrievalMetrics
    ) -> None: ...

    def record_verdict(
        self, run_configuration: RunConfiguration, metrics: VerdictMetrics
    ) -> None: ...

    def commit(self) -> None: ...
