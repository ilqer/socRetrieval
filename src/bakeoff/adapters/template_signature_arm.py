"""A7: query by example over template signatures. One file and one registry line (ARCHITECTURE 6.4).

Aimed at PRECEDENT, the class every arm that reads the question fails. A precedent question names
the seed's own testbed, addresses and times, which are what a precedent does not share: the same
technique run elsewhere writes the same shapes of line with other values in them. So this arm
never reads the question's text. Its query is an example, the anchor event and the session window
around it, written as the Drain3 templates their lines were mined into (ARCHITECTURE 17), and it
ranks the rung's documents by TF-IDF cosine against that signature.

Four options, each read off the plan:

    chunk_unit          what a document is, as for A1: an event, an entity session window or a
                        fixed 25-line window. Default: the protocol's `chunking.index_unit`.
    example_scope       `anchor_session_window` (default), or `anchor_event` alone.
    include_parameters  the values Drain3 lifted out of each line join the signature. Off by
                        default: one incident shares them, and a precedent is expected not to.
    exclude             events never handed back, whatever they score: `anchor_session_window`
                        (default), `anchor_host` or `nothing`.

It reads what the corpus build stores on every event and never a label: the template and its
parameters, and the entities and timestamps that cut a session window, through the chunker and the
session windows every arm shares, which are label-blind by construction.

The default exclusion follows what the gold rule counts. A precedent is any attack event of another
run carrying one of the seed's steps (`precedent_gold`), whichever run came first and on whatever
host. So nothing earlier-only is offered, and the anchor's host is kept by default: the AIT-LDS
testbeds run the same hosts under the same names, and leaving the host out leaves the precedents on
it out too. The anchor's own session window is what an arm can see of the seed's incident still
running. It is not the run itself: testbeds sharing host names and overlapping in time can share a
window, though no AIT-LDS anchor's window holds a precedent of its own query at 10k or 100k.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import Retriever
from bakeoff.domain.chunking import ChunkingOptions, ChunkUnit, split_into_chunks
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderProfile, render_event
from bakeoff.domain.retrieval import (
    IndexStatistics,
    RetrievalResult,
    RetrievedEvidence,
    ScoredDocument,
    ScoredEventId,
    event_ranking_from_documents,
)
from bakeoff.domain.sampling_units import group_into_session_windows

ARM_ID = "a7_template_signature"

TEMPLATE_TERM_PREFIX = "template:"
PARAMETER_TERM_PREFIX = "parameter:"
"""A parameter is a value from inside a line and a template identifier is a hash, so the two can
spell the same text by accident; a term says which it is."""

type Signature = Counter[str]
type FloatArray = NDArray[np.float64]


class ExampleScope(Enum):
    """What the example the rung is compared against is taken from."""

    ANCHOR_EVENT = "anchor_event"
    ANCHOR_SESSION_WINDOW = "anchor_session_window"


class AnchorExclusion(Enum):
    """Which events around the anchor are never handed back, whatever they score."""

    NOTHING = "nothing"
    ANCHOR_SESSION_WINDOW = "anchor_session_window"
    ANCHOR_HOST = "anchor_host"


class TemplateSignatureArm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        protocol = dependencies.protocol
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._options = dict(options)
        self._render_profile = RenderProfile.from_protocol(protocol)
        self._chunking = ChunkingOptions.from_protocol(
            protocol, unit=_choice(options, "chunk_unit", ChunkUnit)
        )
        self._example_scope = (
            _choice(options, "example_scope", ExampleScope) or ExampleScope.ANCHOR_SESSION_WINDOW
        )
        self._exclusion = (
            _choice(options, "exclude", AnchorExclusion) or AnchorExclusion.ANCHOR_SESSION_WINDOW
        )
        self._includes_parameters = _flag(options, "include_parameters")
        self._index: _SignatureIndex | None = None
        self._event_by_id: dict[str, NormalizedEvent] = {}
        self._session_window_by_event_id: dict[str, tuple[NormalizedEvent, ...]] = {}
        self._event_ids_by_host: dict[str, frozenset[str]] = {}
        self._document_ids: tuple[str, ...] = ()
        self._event_ids_by_document: dict[str, tuple[str, ...]] = {}

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Reads the rung, cuts it into documents and session windows, and weighs every term."""
        events = tuple(self._event_store.read(corpus_slice))
        if not events:
            raise IndexBuildError(
                f"{ARM_ID}: {corpus_slice.corpus_id} at rung {corpus_slice.rung_size} holds no "
                "events, so there is nothing to index; the slice was never built"
            )
        started_seconds = self._clock.monotonic_seconds()
        chunks = split_into_chunks(events, self._chunking)
        windows = group_into_session_windows(
            events, self._chunking.session_key_names, self._chunking.inactivity_split_minutes
        )
        event_ids_by_host: dict[str, set[str]] = defaultdict(set)
        for event in events:
            event_ids_by_host[event.entities.host_name].add(event.event_id)
        self._event_by_id = {event.event_id: event for event in events}
        self._session_window_by_event_id = {
            event.event_id: window for window in windows for event in window
        }
        self._event_ids_by_host = {
            host_name: frozenset(event_ids) for host_name, event_ids in event_ids_by_host.items()
        }
        self._document_ids = tuple(chunk.document_id for chunk in chunks)
        self._event_ids_by_document = {chunk.document_id: chunk.event_ids for chunk in chunks}
        self._index = _SignatureIndex([self._signature_of(chunk.events) for chunk in chunks])
        return IndexStatistics(
            document_count=len(chunks),
            build_seconds=self._clock.monotonic_seconds() - started_seconds,
            size_bytes=self._index.size_bytes,
        )

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        if self._index is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is nothing to search")
        started_at = self._clock.monotonic_seconds()
        anchor = self._event_by_id.get(query.anchor.event_id)
        # Below its minimum rung a query's anchor may be absent. With no example there is nothing
        # to look for, and inventing a ranking would be worse.
        ranked = () if anchor is None else self._ranked_events(self._index, anchor, depth)
        elapsed_seconds = self._clock.monotonic_seconds() - started_at
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=scored.event_id,
                    rendered_text=render_event(
                        self._event_by_id[scored.event_id], self._render_profile
                    ),
                    score=scored.score,
                    rank=rank,
                )
                for rank, scored in enumerate(ranked, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=self._configuration_digest(),
        )

    def _ranked_events(
        self, index: _SignatureIndex, anchor: NormalizedEvent, depth: int
    ) -> tuple[ScoredEventId, ...]:
        similarities = index.cosine_similarities(self._signature_of(self._example_of(anchor)))
        # A document sharing no term with the example is not a candidate at all: padding the list
        # with the rest of the rung would let a gold event count as found on no signal whatever.
        candidates = np.flatnonzero(similarities > 0.0)
        # Stable, so documents scoring the same keep the chunker's order, which is the time their
        # first event happened and then its identifier, never the order the store returned.
        ranked_documents = candidates[np.argsort(-similarities[candidates], kind="stable")]
        excluded = self._excluded_event_ids(anchor)
        # Documents expand into events, the excluded ones leave, and only then is the list cut, as
        # in A1. A prefix at a time: the candidates can be the whole rung, and `depth` documents
        # past the excluded events nearly always reach `depth` events.
        document_count = depth + len(excluded)
        while True:
            expanded = event_ranking_from_documents(
                [
                    ScoredDocument(
                        document_id=self._document_ids[position],
                        score=float(similarities[position]),
                    )
                    for position in ranked_documents[:document_count]
                ],
                self._event_ids_by_document,
            )
            kept = tuple(scored for scored in expanded if scored.event_id not in excluded)
            if len(kept) >= depth or document_count >= len(ranked_documents):
                return kept[:depth]
            document_count *= 2

    def _example_of(self, anchor: NormalizedEvent) -> tuple[NormalizedEvent, ...]:
        if self._example_scope is ExampleScope.ANCHOR_EVENT:
            return (anchor,)
        return self._session_window_by_event_id[anchor.event_id]

    def _excluded_event_ids(self, anchor: NormalizedEvent) -> frozenset[str]:
        if self._exclusion is AnchorExclusion.NOTHING:
            return frozenset()
        if self._exclusion is AnchorExclusion.ANCHOR_HOST:
            return self._event_ids_by_host[anchor.entities.host_name]
        return frozenset(
            event.event_id for event in self._session_window_by_event_id[anchor.event_id]
        )

    def _signature_of(self, events: Iterable[NormalizedEvent]) -> Signature:
        signature: Signature = Counter()
        for event in events:
            if event.template_id is None or event.template is None:
                raise IndexBuildError(
                    f"{ARM_ID}: {event.event_id} was never mined, and a signature is made of "
                    "templates; rebuild the slice with a template miner"
                )
            signature[f"{TEMPLATE_TERM_PREFIX}{event.template_id}"] += 1
            if self._includes_parameters:
                signature.update(
                    f"{PARAMETER_TERM_PREFIX}{parameter}" for parameter in event.template.parameters
                )
        return signature

    def _configuration_digest(self) -> str:
        """What produced this list, stamped on it. The run's own hash is the sink's business."""
        return canonical_digest({"arm_id": ARM_ID, "options": self._options})[:12]


class _SignatureIndex:
    """TF-IDF over signature terms, kept as one posting list per term.

    Term frequency is sublinear, one plus its logarithm (Manning, Raghavan and Schütze, 2008,
    section 6.4.1), so the line a session window repeats most, a resolver answering the same name
    all day, does not drown the rest of its signature. Inverse document frequency is smoothed as
    scikit-learn smooths it, so a template every document holds still counts for something rather
    than nothing. Written out rather than imported: scikit-learn is the `classical` extra, and an
    arm in the base install cannot need one. A query touches only the posting lists of its terms.
    """

    def __init__(self, signatures: Sequence[Signature]) -> None:
        self._document_count = len(signatures)
        positions_by_term: dict[str, list[int]] = defaultdict(list)
        counts_by_term: dict[str, list[int]] = defaultdict(list)
        for position, signature in enumerate(signatures):
            for term, count in signature.items():
                positions_by_term[term].append(position)
                counts_by_term[term].append(count)
        self._inverse_frequency_by_term = {
            term: _inverse_document_frequency(self._document_count, len(positions))
            for term, positions in positions_by_term.items()
        }
        squared_lengths = np.zeros(self._document_count, dtype=np.float64)
        unnormalised: dict[str, tuple[NDArray[np.int64], FloatArray]] = {}
        for term, positions in positions_by_term.items():
            documents = np.array(positions, dtype=np.int64)
            weights = _sublinear(counts_by_term[term]) * self._inverse_frequency_by_term[term]
            # A document lists a term once, so no position repeats within one posting list.
            squared_lengths[documents] += weights * weights
            unnormalised[term] = (documents, weights)
        lengths = np.sqrt(squared_lengths)
        self._postings = {
            term: (documents, weights / lengths[documents])
            for term, (documents, weights) in unnormalised.items()
        }

    @property
    def size_bytes(self) -> int:
        return sum(
            int(documents.nbytes + weights.nbytes) for documents, weights in self._postings.values()
        )

    def cosine_similarities(self, example: Signature) -> FloatArray:
        """Every document's cosine against the example, zero where the two share no term."""
        terms = tuple(example)
        weights = _sublinear([example[term] for term in terms]) * np.array(
            [
                self._inverse_frequency_by_term.get(
                    term, _inverse_document_frequency(self._document_count, 0)
                )
                for term in terms
            ]
        )
        similarities = np.zeros(self._document_count, dtype=np.float64)
        length = float(np.linalg.norm(weights))
        if length == 0.0:
            return similarities
        for term, weight in zip(terms, weights / length, strict=True):
            if term in self._postings:
                documents, document_weights = self._postings[term]
                similarities[documents] += weight * document_weights
        return similarities


def _sublinear(counts: Sequence[int]) -> FloatArray:
    return 1.0 + np.log(np.array(counts, dtype=np.float64))


def _inverse_document_frequency(document_count: int, containing_count: int) -> float:
    return math.log((1 + document_count) / (1 + containing_count)) + 1.0


@register_arm(ARM_ID)
def build_template_signature_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return TemplateSignatureArm(dependencies, options)


def _choice[Choice: ChunkUnit | ExampleScope | AnchorExclusion](
    options: Mapping[str, ProtocolValue], name: str, choices: type[Choice]
) -> Choice | None:
    """One sweep axis read off the arm's options, or None to take the default."""
    value = options.get(name)
    if value is None:
        return None
    try:
        return choices(value)
    except ValueError as unknown:
        raise InvalidConfigurationError(
            f"{name}={value!r} is not one of {[choice.value for choice in choices]}"
        ) from unknown


def _flag(options: Mapping[str, ProtocolValue], name: str) -> bool:
    """Off unless the plan turns it on."""
    value = options.get(name, False)
    if not isinstance(value, bool):
        raise InvalidConfigurationError(f"{name} must be a flag, got {value!r}")
    return value
