"""A closed selection read back from what `run sweep --json` printed.

Selection takes hours at the 100k rung and reporting takes minutes, so reporting can run again on
its own: to write a table the first report did not, or after a crash in reporting. The same
winners read the reporting split, and nothing else does. This file is not a way to choose: the
sweep refuses any configuration its plan never offered, and editing the file by hand would be
choosing on the reporting split by another name.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from bakeoff.adapters.sweep_plan_file import read_options
from bakeoff.domain.errors import MalformedSweepPlanError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.sweep_plan import ClosedSelection, SelectedConfiguration


def read_closed_selection(path: Path, corpus_id: str) -> ClosedSelection:
    """Reads every configuration the file names, refusing the file rather than part of it."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as unreadable:
        raise MalformedSweepPlanError(f"{path}: {unreadable}") from unreadable
    selected = document.get("selected") if isinstance(document, Mapping) else None
    if not isinstance(selected, list):
        raise MalformedSweepPlanError(f"{path}: a closed selection holds a 'selected' list")
    return ClosedSelection(
        corpus_id=corpus_id, chosen=tuple(_configuration(entry, path) for entry in selected)
    )


def _configuration(entry: object, path: Path) -> SelectedConfiguration:
    if not isinstance(entry, Mapping):
        raise MalformedSweepPlanError(f"{path}: a selected configuration is an object: {entry!r}")
    options = entry.get("options")
    if not isinstance(options, Mapping):
        raise MalformedSweepPlanError(f"{path}: {entry.get('arm_id')!r} has no options object")
    try:
        return SelectedConfiguration(
            arm_id=_text(entry, "arm_id", path),
            rung_size=_integer(entry, "rung_size", path),
            query_class=QueryClass(_text(entry, "query_class", path)),
            options=read_options(options),
            selection_metric=_text(entry, "selection_metric", path),
            selection_score=_number(entry, "selection_score", path),
            swept_configuration_count=_integer(entry, "swept_configuration_count", path),
        )
    except ValueError as unknown:
        raise MalformedSweepPlanError(f"{path}: {unknown}") from unknown


def _text(entry: Mapping[str, object], key: str, path: Path) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MalformedSweepPlanError(f"{path}: {key} is required and must be text")
    return value


def _integer(entry: Mapping[str, object], key: str, path: Path) -> int:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise MalformedSweepPlanError(f"{path}: {key} is required and must be an integer")
    return value


def _number(entry: Mapping[str, object], key: str, path: Path) -> float:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MalformedSweepPlanError(f"{path}: {key} is required and must be a number")
    return float(value)
