"""Every abstraction in this project. Nothing else defines one.

"Is this an interface?" is answerable by import path rather than by remembering a convention.
These are Protocols, so an adapter implements one without importing it and the dependency arrow
stays pointed inward. Each port exists because a named substitution axis already has more than one
real implementation; see ARCHITECTURE.md section 6.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from bakeoff.domain.agents import AgentLoopLog, AgentReply, AgentTranscript
from bakeoff.domain.events import CorpusSlice, NormalizedEvent, TemplateAssignment
from bakeoff.domain.metrics import (
    CaseOutcome,
    QueryOutcome,
    RetrievalMetrics,
    ScoringRequest,
    VerdictMetrics,
)
from bakeoff.domain.prompts import AnswerVocabulary, Prompt
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import (
    IndexedDocument,
    IndexStatistics,
    RetrievalResult,
    ScoredDocument,
)
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.domain.sweep_plan import MeasuredConfiguration
from bakeoff.domain.verdict_scoring import AnsweredCase, GeneratedCase
from bakeoff.domain.verdicts import GenerationResult, TokenPrices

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

    def answer_vocabulary(self, data_root: Path) -> AnswerVocabulary:
        """The corpus's own names for its runs and steps, which the mode-E prompt lists."""
        ...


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


@dataclass(frozen=True, slots=True)
class DocumentEmbeddings:
    """One vector per document, and what embedding them from nothing costs on this box.

    The cost is charged even when the vectors were remembered from an earlier configuration:
    `index_build_seconds` reports what building the index costs, not how lucky one configuration
    was to follow another that embedded the same texts.
    """

    vectors: FloatMatrix
    embedding_seconds: float


class EmbeddingModel(Protocol):
    """Swapped across devices and for a deterministic fake in tests."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> DocumentEmbeddings: ...

    def embed_query(self, text: str, instruction_prefix: str | None) -> FloatVector: ...

    def pieces_within_window(self, texts: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        """Each text cut into consecutive pieces that each fit the model's input window.

        A text that already fits comes back whole, as a single piece. Only the model's own
        tokeniser knows where its window ends, so the cut is the model's to make.
        """
        ...


class Reranker(Protocol):
    """Created with A4, where a second implementation makes the axis real (ARCHITECTURE 6.1).

    A cross-encoder reads the query and one document together rather than embedding each alone,
    so it cannot be an index: it scores a candidate pool the cheap legs already produced
    (`rerank.candidate_pool_size`).
    """

    @property
    def model_id(self) -> str: ...

    def rerank(
        self, query_text: str, candidates: Sequence[IndexedDocument], depth: int
    ) -> tuple[ScoredDocument, ...]: ...


class TokenCounter(Protocol):
    """How much of a model's context window a text consumes, which only its own tokeniser knows.

    Created with A0, where the second implementation makes the axis real (ARCHITECTURE 6.1): the
    generator's own tokeniser on the box, and a deterministic fake in the suite. Nothing here
    estimates. A0's eligibility is a token count compared against a window, so a count from the
    wrong tokeniser — or from characters divided by four — is a number that was never measured,
    and the arm would report having run long context on a rung that never fit.

    Not `lexical_tokenising`, which cuts documents into the terms BM25 indexes. A term is a
    retrieval unit and a token is a unit of context; the two are counted for different reasons and
    never interchangeable.
    """

    @property
    def model_id(self) -> str: ...

    def count(self, text: str) -> int: ...


class AgentModel(Protocol):
    """The model inside A5 and A6: shown the question, the tools and every call so far, it names
    the next call. A local server on the box, a scripted fake in the suite (ARCHITECTURE 6.3).

    Each reply carries what asking cost, as a generation does: the loop's calls are part of what a
    case costs, and only the model's server can count them."""

    @property
    def model_id(self) -> str: ...

    def next_call(self, transcript: AgentTranscript) -> AgentReply: ...


class Retriever(Protocol):
    """The benchmark itself: seven arms and the controls that produce a ranked list."""

    @property
    def arm_id(self) -> str: ...

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics: ...

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult: ...


class Generator(Protocol):
    """A local server, a manual transcript path, and a deterministic fake.

    Handed the finished prompt rather than the evidence: the prompt is built once, by the mode-E
    runner (`domain/prompts.py`), so every generator reads the identical text and none of them
    renders, orders or cuts evidence in a way of its own.
    """

    @property
    def provider(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult: ...


class Classifier(Protocol):
    """A random forest on the box, a deterministic fake in the suite (protocol §3 r40).

    Takes plain rows of numbers rather than a framework's own matrix type, so the domain that
    builds the features never learns which library is fitted on them.
    """

    @property
    def model_id(self) -> str: ...

    def fit(self, vectors: Sequence[Sequence[float]], labels: Sequence[bool]) -> None: ...

    def predict_is_attack(self, vectors: Sequence[Sequence[float]]) -> tuple[bool, ...]: ...


class Detector(Protocol):
    """C1 and C2: a control that reaches a verdict with no generator in it.

    Not a `Retriever`, because neither produces a ranked list and neither is scored on one. Not a
    `Generator` either, though it returns what one returns: `generate` is handed the evidence an
    arm retrieved, and these two are handed nothing — C1 has to be fitted on the whole rung and
    C2 has to read the alerts shipped beside it, both before any query arrives. An implementation
    of `Generator` here would take an evidence argument it must ignore and would still have
    nowhere to be prepared. The axis is real rather than hypothetical: two controls fill this,
    and they share exactly these two calls (ARCHITECTURE.md section 6).
    """

    @property
    def control_id(self) -> str: ...

    @property
    def model_version(self) -> str:
        """What decides inside the control — C1's classifier, C2's alert sources — which its
        verdict row names where a generator's model would stand."""
        ...

    @property
    def preparation_finding(self) -> str:
        """What `prepare` found that its verdicts cannot be read without: C1's shortcut check,
        C2's count of alerts. Reported beside the verdicts and never acted on (phase 5 gate)."""
        ...

    def prepare(
        self, corpus_slice: CorpusSlice, reporting_queries: Sequence[EvaluationQuery]
    ) -> None:
        """Reads the whole rung before any query arrives.

        Told the reporting split, which the control is judged on: selection never reads it
        (`sweep.reporting_split_used_for_selection`), so a control that learns from the rung must
        never learn from it either. A control that learns nothing has nothing to keep it out of.
        """
        ...

    def decide(self, query: EvaluationQuery) -> GenerationResult: ...


class RetrievalScorer(Protocol):
    """Mode R. Computed from the ranked list with no generator involved."""

    def score(
        self, results: Sequence[RetrievalResult], request: ScoringRequest
    ) -> RetrievalMetrics: ...

    def score_each_query(
        self, results: Sequence[RetrievalResult], request: ScoringRequest
    ) -> tuple[QueryOutcome, ...]: ...


class VerdictScorer(Protocol):
    """Mode E. Deterministic, because no model judges another model."""

    def score(
        self,
        cases: Sequence[AnsweredCase],
        request: ScoringRequest,
        prices: TokenPrices,
    ) -> VerdictMetrics: ...


class ResultSink(Protocol):
    """Durable in production, in-memory in tests. Commit is atomic: all of it, or none of it."""

    def record_retrieval(
        self, run_configuration: RunConfiguration, metrics: RetrievalMetrics
    ) -> None: ...

    def record_verdict(
        self, run_configuration: RunConfiguration, metrics: VerdictMetrics
    ) -> None: ...

    def record_query_outcomes(
        self, run_configuration: RunConfiguration, outcomes: Sequence[QueryOutcome]
    ) -> None:
        """What each query scored, beside the means; the paired tests read these."""
        ...

    def record_case_outcomes(
        self, run_configuration: RunConfiguration, outcomes: Sequence[CaseOutcome]
    ) -> None:
        """What each mode-E case scored, beside the verdict means: protocol 4.6 decides a verdict
        cell by exact McNemar on each case's false-negative outcome, which a mean cannot give."""
        ...

    def record_agent_loop_logs(
        self, run_configuration: RunConfiguration, logs: Sequence[AgentLoopLog]
    ) -> None:
        """Every call each case's agent loop made, beside the verdicts it led to
        (`arms.a5_text_to_query.log_every_query`): without it, a verdict reached on no evidence
        says nothing about why."""
        ...

    def commit(self) -> None: ...


class SweepProgress(Protocol):
    """Each measurement the moment it exists. Durable in production, in-memory in tests.

    Not the results table, which commits whole or not at all: this is what a sweep that dies after
    hours keeps, every configuration it finished, in the order it finished them, and what a rerun
    is handed back (`run sweep --resume-from`) so selection does not measure them a second time.
    """

    def record_measured(self, measurement: MeasuredConfiguration) -> None: ...


class GenerationTrail(Protocol):
    """Each mode-E case the moment its reply is read. Durable in production, in-memory in tests.

    Not the verdict table, which commits whole or not at all: this is what a run keeps when the
    generator goes away hours in, every case it already paid for, and what a rerun is handed back
    (`run verdicts --resume-from`) so those cases are not generated a second time.
    """

    def record_generated(self, case: GeneratedCase) -> None: ...
