"""BM25 over the rendered documents, filling `LexicalIndex` (protocol `lexical.*`).

Real BM25 from `bm25s`, not a database's `ts_rank`: ranking by a relevance function the protocol
did not choose is the P2 confound, and it would be reported as BM25's result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import bm25s
import numpy as np

from bakeoff.application.ports import Clock
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.lexical_tokenising import TokenisingOptions, tokenise
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.retrieval import IndexedDocument, IndexStatistics, ScoredDocument

IMPLEMENTATION_THIS_MODULE_IS = "bm25s"
SCORING_METHOD = "lucene"
"""`lexical.implementation`'s provenance names the method: BM25L, BM25+ and Lucene's variant
differ in how they floor the term-frequency component, and the note pins Lucene's."""


@dataclass(frozen=True, slots=True)
class Bm25sOptions:
    """The arm's own sweep axes, plus the tokeniser they sit on top of."""

    k1: float
    b: float
    tokenising: TokenisingOptions

    def __post_init__(self) -> None:
        if self.k1 < 0.0:
            raise InvalidConfigurationError(f"k1 {self.k1} is negative")
        if not 0.0 <= self.b <= 1.0:
            raise InvalidConfigurationError(f"b {self.b} is outside [0, 1]")

    @classmethod
    def from_arm_options(
        cls, protocol: ProtocolConstants, options: Mapping[str, ProtocolValue]
    ) -> Bm25sOptions:
        """The protocol's values with the sweep's own on top, named as the protocol names them.

        The option names live here rather than in the composition root: they belong to the
        parameters this adapter has, and the root's job is to choose the class, not to know its
        dials.
        """
        return cls.from_protocol(
            protocol,
            k1=_decimal(options, "k1"),
            b=_decimal(options, "b"),
            emits_subtokens=_flag(options, "emit_subtokens"),
        )

    @classmethod
    def from_protocol(
        cls,
        protocol: ProtocolConstants,
        k1: float | None = None,
        b: float | None = None,
        emits_subtokens: bool | None = None,
    ) -> Bm25sOptions:
        implementation = protocol.require_text("lexical.implementation")
        if implementation != IMPLEMENTATION_THIS_MODULE_IS:
            raise InvalidConfigurationError(
                f"lexical.implementation is frozen at {implementation}; this adapter is "
                f"{IMPLEMENTATION_THIS_MODULE_IS}"
            )
        return cls(
            k1=protocol.require_decimal("lexical.k1") if k1 is None else k1,
            b=protocol.require_decimal("lexical.b") if b is None else b,
            tokenising=TokenisingOptions.from_protocol(protocol, emits_subtokens),
        )


class Bm25sLexicalIndex:
    """Fills `LexicalIndex`; it is a Protocol, so nothing here imports it."""

    def __init__(self, options: Bm25sOptions, clock: Clock) -> None:
        self._options = options
        self._clock = clock
        self._document_ids: tuple[str, ...] = ()
        self._index: bm25s.BM25 | None = None

    def build(self, documents: Sequence[IndexedDocument]) -> IndexStatistics:
        if not documents:
            raise IndexBuildError("no documents to index; an empty index scores every query zero")
        started_at = self._clock.monotonic_seconds()
        self._document_ids = tuple(document.document_id for document in documents)
        corpus = [
            list(tokenise(document.text, self._options.tokenising)) for document in documents
        ]
        index = bm25s.BM25(k1=self._options.k1, b=self._options.b, method=SCORING_METHOD)
        index.index(corpus, show_progress=False)
        self._index = index
        return IndexStatistics(
            document_count=len(documents),
            build_seconds=self._clock.monotonic_seconds() - started_at,
            size_bytes=_score_matrix_bytes(index),
        )

    def search(self, query_text: str, depth: int) -> tuple[ScoredDocument, ...]:
        """The best `depth` documents, with the ones BM25 scored zero left out.

        A zero score means the document shares no term with the query. Returning it anyway would
        pad the ranked list to `depth` with arbitrary documents, and a gold event that happened to
        sit in one would be counted as a hit the arm did not earn.
        """
        index = self._index
        if index is None:
            raise IndexBuildError("search before build: this index holds no documents")
        query_terms = list(tokenise(query_text, self._options.tokenising))
        if not query_terms:
            return ()
        # bm25s refuses a k larger than the corpus rather than returning what it has.
        wanted = min(depth, len(self._document_ids))
        positions, scores = index.retrieve([query_terms], k=wanted, show_progress=False)
        return tuple(
            ScoredDocument(document_id=self._document_ids[int(position)], score=float(score))
            for position, score in zip(positions[0], scores[0], strict=True)
            if score > 0.0
        )


def _decimal(options: Mapping[str, ProtocolValue], name: str) -> float | None:
    value = options.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidConfigurationError(f"{name} must be a number, got {value!r}")
    return float(value)


def _flag(options: Mapping[str, ProtocolValue], name: str) -> bool | None:
    value = options.get(name)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise InvalidConfigurationError(f"{name} must be a flag, got {value!r}")
    return value


def _score_matrix_bytes(index: bm25s.BM25) -> int:
    """What the index costs in memory, which is a reported column and an axis of the comparison."""
    return sum(
        int(value.nbytes) for value in index.scores.values() if isinstance(value, np.ndarray)
    )
