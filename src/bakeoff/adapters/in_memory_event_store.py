from __future__ import annotations

from collections.abc import Iterable, Iterator

from bakeoff.domain.errors import (
    CorpusNotAvailableError,
    InvalidConfigurationError,
    SliceAlreadyWrittenError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent


class InMemoryEventStore:
    """The test double: the same contract as the Parquet store, with nothing on disk."""

    def __init__(self) -> None:
        self._slices: dict[str, tuple[NormalizedEvent, ...]] = {}

    def write(self, corpus_slice: CorpusSlice, events: Iterable[NormalizedEvent]) -> None:
        if corpus_slice.slice_id in self._slices:
            raise SliceAlreadyWrittenError(corpus_slice.slice_id)
        # Drained before anything is stored, so a source that fails midway leaves no slice behind.
        ordered = tuple(sorted(events, key=lambda event: (event.timestamp_utc, event.event_id)))
        if len(ordered) != corpus_slice.event_count:
            raise InvalidConfigurationError(
                f"{corpus_slice.slice_id} claims {corpus_slice.event_count} events, "
                f"got {len(ordered)}"
            )
        self._slices[corpus_slice.slice_id] = ordered

    def read(self, corpus_slice: CorpusSlice) -> Iterator[NormalizedEvent]:
        return iter(self._require(corpus_slice))

    def event_count(self, corpus_slice: CorpusSlice) -> int:
        return len(self._require(corpus_slice))

    def _require(self, corpus_slice: CorpusSlice) -> tuple[NormalizedEvent, ...]:
        try:
            return self._slices[corpus_slice.slice_id]
        except KeyError as absent:
            raise CorpusNotAvailableError(f"{corpus_slice.slice_id} was never written") from absent
