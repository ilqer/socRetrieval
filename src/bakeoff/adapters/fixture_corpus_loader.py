"""Loads the committed fixture corpus, so the whole suite runs with no real corpus present."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from bakeoff.adapters.fixture_normalizer import normalize_fixture_record
from bakeoff.adapters.raw_log_record import RawLogRecord
from bakeoff.domain.errors import CorpusNotAvailableError, DanglingLabelError
from bakeoff.domain.events import EventLabels, NormalizedEvent
from bakeoff.domain.prompts import AnswerVocabulary

LABELS_FILE_NAME: Final = "labels.csv"
LOG_FILE_PATTERN: Final = "*.log"

type LineAddress = tuple[str, int]


class FixtureCorpusLoader:
    corpus_id = "fixture"

    def load(self, data_root: Path) -> Iterator[NormalizedEvent]:
        if not data_root.is_dir():
            raise CorpusNotAvailableError(f"no fixture corpus at {data_root}")
        labels = _read_labels(data_root / LABELS_FILE_NAME)
        events: list[NormalizedEvent] = []
        for log_file in sorted(data_root.glob(LOG_FILE_PATTERN)):
            for line_number, raw_text in enumerate(log_file.read_text().splitlines(), start=1):
                record = RawLogRecord(
                    source_path=log_file.name,
                    line_number=line_number,
                    raw_text=raw_text,
                    source_system=log_file.stem,
                )
                events.append(
                    normalize_fixture_record(record, labels.pop((log_file.name, line_number), None))
                )
        if labels:
            raise DanglingLabelError(f"labels point at lines that do not exist: {sorted(labels)}")
        # Attack lines are appended to auth.log out of time order on purpose, and events from two
        # files interleave, so file position must never stand in for time. Identifier breaks ties.
        events.sort(key=lambda event: (event.timestamp_utc, event.event_id))
        return iter(events)

    def answer_vocabulary(self, data_root: Path) -> AnswerVocabulary:
        """The runs and steps its labels name, in the order the labels file first names them."""
        labels = _read_labels(data_root / LABELS_FILE_NAME).values()
        return AnswerVocabulary(
            run_noun="run",
            run_ids=tuple(dict.fromkeys(label.run_id for label in labels)),
            step_labels=tuple(dict.fromkeys(label.step_label for label in labels)),
        )


def _read_labels(labels_path: Path) -> dict[LineAddress, EventLabels]:
    if not labels_path.is_file():
        return {}
    with labels_path.open(newline="") as handle:
        return {
            (row["file"], int(row["line_number"])): EventLabels(
                run_id=row["run_id"], step_label=row["step_label"]
            )
            for row in csv.DictReader(handle)
        }
