"""A mode-E run's progress on disk: one JSON line per case answered, on disk before the next.

The verdict table commits whole or not at all (`parquet_result_sink`), which is right for a table
and leaves nothing behind when the generator goes away hours into a run. This file is every case
answered so far, in order, readable while the run goes and after it dies, and
`run verdicts --resume-from` reads it back so a rerun asks the generator only for what is still
missing. It sits beside the run directory like a sweep's trail (`sweep_progress_file`), never
inside it, and is read back only as the cases it holds, never as a results table.

A line the run died while writing (the last one, with no newline after it) is not a record and is
left out, so its case is generated again. Any other line that cannot be read refuses the whole
trail: reusing part of a trail nobody can vouch for would score replies to prompts nobody can name.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX
from bakeoff.application.ports import Clock
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.verdict_scoring import GeneratedCase
from bakeoff.domain.verdicts import GenerationResult, Verdict, VerdictClassification

_LINE_END = "\n"


class GenerationTrailFile:
    def __init__(self, runs_root: Path, run_id: str, clock: Clock, narration: TextIO) -> None:
        self.path = runs_root / f"{run_id}{PROGRESS_SUFFIX}"
        if self.path.exists():
            raise SliceAlreadyWrittenError(
                f"{self.path} already holds a run's progress; a trail is never appended to twice"
            )
        self._clock = clock
        self._narration = narration

    def record_generated(self, case: GeneratedCase) -> None:
        generation = case.generation
        record = {
            "arm_cell_id": case.arm_cell_id,
            "config_hash": case.config_hash,
            "query_id": case.query_id,
            "prompt_digest": case.prompt_digest,
            "is_unreadable_reply": case.is_unreadable_reply,
            "verdict": _serialise_verdict(generation.verdict),
            "input_token_count": generation.input_token_count,
            "output_token_count": generation.output_token_count,
            "generation_latency_ms": generation.generation_latency_ms,
            "provider": generation.provider,
            "model_version": generation.model_version,
            "malicious_probability": generation.malicious_probability,
            "answered_count": case.answered_count,
            "planned_count": case.planned_count,
            "recorded_at_utc": self._clock.now_utc().isoformat(),
        }
        line = json.dumps(record, sort_keys=True) + _LINE_END
        with self.path.open("a", encoding="utf-8", newline=_LINE_END) as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        print(
            f"answered {case.answered_count}/{case.planned_count}  {case.arm_cell_id}  "
            f"{case.query_id}  {_describe_reply(case)}  "
            f"{generation.generation_latency_ms:.0f} ms",
            file=self._narration,
            flush=True,
        )


def read_generation_trail(path: Path) -> tuple[GeneratedCase, ...]:
    """Every case a trail holds, in the order it was answered, refusing any line it cannot read."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as unreadable:
        raise InvalidConfigurationError(f"{path}: {unreadable}") from unreadable
    lines = text.split(_LINE_END)
    # The writer ends every record with a newline, so whatever follows the last one is a record
    # the run died while writing.
    whole_lines = lines[:-1]
    return tuple(
        _read_case(line, path, line_number) for line_number, line in enumerate(whole_lines, start=1)
    )


def _serialise_verdict(verdict: Verdict) -> Mapping[str, object]:
    return {
        "classification": verdict.classification.value,
        "confidence": verdict.confidence,
        "cited_event_ids": list(verdict.cited_event_ids),
        "answer_set": list(verdict.answer_set),
        "rationale": verdict.rationale,
        "has_abstained": verdict.has_abstained,
    }


def _describe_reply(case: GeneratedCase) -> str:
    verdict = case.generation.verdict
    if case.is_unreadable_reply:
        return "unreadable reply"
    return "abstained" if verdict.has_abstained else verdict.classification.value


def _read_case(line: str, path: Path, line_number: int) -> GeneratedCase:
    where = f"{path}:{line_number}"
    try:
        record = json.loads(line)
    except json.JSONDecodeError as malformed:
        raise InvalidConfigurationError(f"{where}: not a JSON line ({malformed.msg})") from None
    if not isinstance(record, Mapping) or "prompt_digest" not in record:
        raise InvalidConfigurationError(
            f"{where}: not a generation trail line; `run verdicts` writes one per case it answers"
        )
    verdict = record.get("verdict")
    if not isinstance(verdict, Mapping):
        raise InvalidConfigurationError(f"{where}: the verdict is not an object")
    try:
        return GeneratedCase(
            arm_cell_id=_text(record, "arm_cell_id", where),
            config_hash=_text(record, "config_hash", where),
            prompt_digest=_text(record, "prompt_digest", where),
            generation=GenerationResult(
                query_id=_text(record, "query_id", where),
                verdict=Verdict(
                    classification=VerdictClassification(_text(verdict, "classification", where)),
                    confidence=_number(verdict, "confidence", where),
                    cited_event_ids=_texts(verdict, "cited_event_ids", where),
                    answer_set=_texts(verdict, "answer_set", where),
                    rationale=_any_text(verdict, "rationale", where),
                    has_abstained=_flag(verdict, "has_abstained", where),
                ),
                input_token_count=_integer(record, "input_token_count", where),
                output_token_count=_integer(record, "output_token_count", where),
                generation_latency_ms=_number(record, "generation_latency_ms", where),
                provider=_text(record, "provider", where),
                model_version=_text(record, "model_version", where),
                malicious_probability=_number_or_none(record, "malicious_probability", where),
            ),
            is_unreadable_reply=_flag(record, "is_unreadable_reply", where),
            answered_count=_integer(record, "answered_count", where),
            planned_count=_integer(record, "planned_count", where),
        )
    except ValueError as unknown:
        raise InvalidConfigurationError(f"{where}: {unknown}") from unknown


def _any_text(record: Mapping[str, object], key: str, where: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise InvalidConfigurationError(f"{where}: {key} is required and must be text")
    return value


def _text(record: Mapping[str, object], key: str, where: str) -> str:
    value = _any_text(record, key, where)
    if not value.strip():
        raise InvalidConfigurationError(f"{where}: {key} is empty")
    return value


def _texts(record: Mapping[str, object], key: str, where: str) -> tuple[str, ...]:
    value = record.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise InvalidConfigurationError(f"{where}: {key} is required and must be a list of text")
    return tuple(str(item) for item in value)


def _integer(record: Mapping[str, object], key: str, where: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidConfigurationError(f"{where}: {key} is required and must be an integer")
    return value


def _number(record: Mapping[str, object], key: str, where: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidConfigurationError(f"{where}: {key} is required and must be a number")
    return float(value)


def _number_or_none(record: Mapping[str, object], key: str, where: str) -> float | None:
    """Absent from a trail written before the column existed, and null where the server gave no
    log probabilities: both read as none."""
    if record.get(key) is None:
        return None
    return _number(record, key, where)


def _flag(record: Mapping[str, object], key: str, where: str) -> bool:
    value = record.get(key)
    if not isinstance(value, bool):
        raise InvalidConfigurationError(f"{where}: {key} is required and must be true or false")
    return value
