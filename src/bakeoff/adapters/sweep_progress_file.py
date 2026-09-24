"""A sweep's progress on disk: one JSON line per measured configuration, on disk before the next.

The results table commits whole or not at all (`parquet_result_sink`), which is right for a table
and leaves nothing behind when a sweep dies six hours in. This file is everything measured so far,
in order, readable while the sweep runs and after it dies. It sits beside the run directory, never
inside it, so nothing that loads a run can mistake a trail for the results table.

`run sweep --resume-from` reads it back (`read_sweep_trail`) as the measurements it holds, never as
a table. A line the sweep died while writing (the last one, with no newline after it) is not a
record and is left out, so its configuration is measured again. Any other line that cannot be read
refuses the whole trail, and so does a line written before trails named the cell digest: reusing a
measurement nobody can place would select on scores from queries nobody can name.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final, TextIO

from bakeoff.application.ports import Clock
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.query_split import SplitRole
from bakeoff.domain.result_rows import (
    ResultCell,
    retrieval_metrics_from_row,
    retrieval_result_row,
)
from bakeoff.domain.sweep_plan import MeasuredConfiguration, RecordedMeasurement

PROGRESS_SUFFIX: Final = ".progress.jsonl"
_LINE_END: Final = "\n"


class SweepProgressFile:
    def __init__(self, runs_root: Path, run_id: str, clock: Clock, narration: TextIO) -> None:
        self.path = runs_root / f"{run_id}{PROGRESS_SUFFIX}"
        if self.path.exists():
            raise SliceAlreadyWrittenError(
                f"{self.path} already holds a sweep's progress; a trail is never appended to twice"
            )
        self._clock = clock
        self._narration = narration

    def record_measured(self, measurement: MeasuredConfiguration) -> None:
        run = measurement.run_configuration
        row = retrieval_result_row(run, measurement.metrics)
        record = dict(row) | {
            "arm_cell_id": run.arm_cell_id,
            "split_role": measurement.split_role.value,
            "cell_digest": measurement.cell_digest,
            "is_reused": measurement.is_reused,
            "measured_count": measurement.measured_count,
            "planned_count": measurement.planned_count,
            "measurement_seconds": measurement.measurement_seconds,
            "selection_metric": measurement.selection_metric,
            "arm_options": run.arm_options,
            "recorded_at_utc": self._clock.now_utc().isoformat(),
        }
        line = json.dumps(record, sort_keys=True, default=_plain_mapping) + _LINE_END
        with self.path.open("a", encoding="utf-8", newline=_LINE_END) as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

        headline = row.get(measurement.selection_metric)
        headline_text = f"{headline:.4f}" if isinstance(headline, float) else str(headline)
        reuse_note = "  reused from a trail" if measurement.is_reused else ""
        print(
            f"{measurement.split_role.value} {measurement.measured_count}/"
            f"{measurement.planned_count}  {run.cell_id}  {run.arm_id} "
            f"{json.dumps(run.arm_options, sort_keys=True, default=_plain_mapping)}  "
            f"{measurement.selection_metric}={headline_text}  "
            f"{measurement.measurement_seconds:.1f} s{reuse_note}",
            file=self._narration,
            flush=True,
        )


def read_sweep_trail(path: Path) -> tuple[RecordedMeasurement, ...]:
    """Every measurement a trail holds, in the order it was measured, refusing any line it cannot
    read."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as unreadable:
        raise InvalidConfigurationError(f"{path}: {unreadable}") from unreadable
    lines = text.split(_LINE_END)
    # The writer ends every record with a newline, so whatever follows the last one is a record
    # the sweep died while writing.
    whole_lines = lines[:-1]
    return tuple(
        _read_measurement(line, path, line_number)
        for line_number, line in enumerate(whole_lines, start=1)
    )


def _plain_mapping(value: object) -> object:
    """Arm options arrive frozen (`MappingProxyType`), which `json` cannot write as it stands."""
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} has no JSON form")


def _read_measurement(line: str, path: Path, line_number: int) -> RecordedMeasurement:
    where = f"{path}:{line_number}"
    try:
        record = json.loads(line)
    except json.JSONDecodeError as malformed:
        raise InvalidConfigurationError(f"{where}: not a JSON line ({malformed.msg})") from None
    if not isinstance(record, Mapping) or "split_role" not in record:
        raise InvalidConfigurationError(
            f"{where}: not a sweep trail line; `run sweep` writes one per configuration it measures"
        )
    if "cell_digest" not in record:
        raise InvalidConfigurationError(
            f"{where}: written before a trail named the cell digest, so nothing says which queries "
            "or which build of the rung it was measured on; a trail that old cannot be resumed from"
        )
    row: dict[str, ResultCell] = {
        key: value
        for key, value in record.items()
        if isinstance(value, str | int | float) and not isinstance(value, bool)
    }
    split_role_text = _text(record, "split_role", where)
    try:
        split_role = SplitRole(split_role_text)
        metrics = retrieval_metrics_from_row(row)
    except ValueError as unknown:
        raise InvalidConfigurationError(f"{where}: {unknown}") from unknown
    except InvalidConfigurationError as unreadable:
        raise InvalidConfigurationError(f"{where}: {unreadable}") from unreadable
    return RecordedMeasurement(
        config_hash=_text(record, "config_hash", where),
        arm_cell_id=_text(record, "arm_cell_id", where),
        split_role=split_role,
        cell_digest=_text(record, "cell_digest", where),
        metrics=metrics,
        measurement_seconds=_number(record, "measurement_seconds", where),
    )


def _text(record: Mapping[str, object], key: str, where: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InvalidConfigurationError(f"{where}: {key} is required and must be text")
    return value


def _number(record: Mapping[str, object], key: str, where: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidConfigurationError(f"{where}: {key} is required and must be a number")
    return float(value)
