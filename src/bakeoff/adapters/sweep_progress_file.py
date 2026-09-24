"""A sweep's progress on disk: one JSON line per measured configuration, on disk before the next.

The results table commits whole or not at all (`parquet_result_sink`), which is right for a table
and leaves nothing behind when a sweep dies six hours in. This file is everything measured so far,
in order, readable while the sweep runs and after it dies. It sits beside the run directory, never
inside it, so nothing that loads a run can mistake a trail for the results table.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final, TextIO

from bakeoff.application.ports import Clock
from bakeoff.domain.errors import SliceAlreadyWrittenError
from bakeoff.domain.result_rows import retrieval_result_row
from bakeoff.domain.sweep_plan import MeasuredConfiguration

PROGRESS_SUFFIX: Final = ".progress.jsonl"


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
            "split_role": measurement.split_role.value,
            "measured_count": measurement.measured_count,
            "planned_count": measurement.planned_count,
            "measurement_seconds": measurement.measurement_seconds,
            "selection_metric": measurement.selection_metric,
            "arm_options": run.arm_options,
            "recorded_at_utc": self._clock.now_utc().isoformat(),
        }
        line = json.dumps(record, sort_keys=True, default=_plain_mapping) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

        headline = row.get(measurement.selection_metric)
        headline_text = f"{headline:.4f}" if isinstance(headline, float) else str(headline)
        print(
            f"{measurement.split_role.value} {measurement.measured_count}/"
            f"{measurement.planned_count}  {run.cell_id}  {run.arm_id} "
            f"{json.dumps(run.arm_options, sort_keys=True, default=_plain_mapping)}  "
            f"{measurement.selection_metric}={headline_text}  "
            f"{measurement.measurement_seconds:.1f} s",
            file=self._narration,
            flush=True,
        )


def _plain_mapping(value: object) -> object:
    """Arm options arrive frozen (`MappingProxyType`), which `json` cannot write as it stands."""
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} has no JSON form")
