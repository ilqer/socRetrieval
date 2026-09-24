"""A sweep plan as a small TOML file: which cells to visit, and what each arm tries in them.

The plan is a file rather than a pile of flags because it is part of the research record. What an
arm swept is a claim the results rest on (protocol `sweep.record_configurations_tried`), and a
claim that lives in somebody's shell history is not one anybody can check.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path

from bakeoff.domain.errors import MalformedSweepPlanError
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.sweep_plan import ArmSweep, SweepPlan


def read_sweep_plan(path: Path) -> SweepPlan:
    """Reads a plan, refusing anything it cannot read rather than running part of it."""
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as unreadable:
        raise MalformedSweepPlanError(f"{path}: {unreadable}") from unreadable

    return SweepPlan(
        corpus_id=_text(document, "corpus_id", path),
        rung_sizes=_integers(document, "rung_sizes", path),
        query_classes=_query_classes(document, path),
        arms=_arms(document, path),
    )


def _arms(document: Mapping[str, object], path: Path) -> tuple[ArmSweep, ...]:
    declared = document.get("arms")
    if not isinstance(declared, list) or not declared:
        raise MalformedSweepPlanError(f"{path}: a plan needs at least one [[arms]] entry")
    return tuple(_arm(entry, path) for entry in declared)


def _arm(entry: object, path: Path) -> ArmSweep:
    if not isinstance(entry, Mapping):
        raise MalformedSweepPlanError(f"{path}: an [[arms]] entry is a table, got {entry!r}")
    options = entry.get("options", [{}])
    if not isinstance(options, list) or not all(isinstance(option, Mapping) for option in options):
        raise MalformedSweepPlanError(
            f"{path}: options for {entry.get('arm_id')!r} is a list of tables, got {options!r}"
        )
    return ArmSweep(
        arm_id=_text(entry, "arm_id", path),
        # An arm with nothing to sweep still tries one configuration, written as an empty table.
        options_to_try=tuple(read_options(option) for option in options) or ({},),
    )


def read_options(option: Mapping[str, object]) -> Mapping[str, ProtocolValue]:
    """One option table, as a plan or a closed selection spells it."""
    return {str(name): _protocol_value(value) for name, value in option.items()}


def _protocol_value(value: object) -> ProtocolValue:
    if isinstance(value, list):
        return tuple(_protocol_value(item) for item in value)
    if isinstance(value, Mapping):
        return {str(name): _protocol_value(item) for name, item in value.items()}
    if isinstance(value, str | int | float | bool):
        return value
    raise MalformedSweepPlanError(f"an option cannot hold {type(value).__name__}")


def _query_classes(document: Mapping[str, object], path: Path) -> tuple[QueryClass, ...]:
    names = document.get("query_classes")
    if not isinstance(names, list) or not names:
        raise MalformedSweepPlanError(f"{path}: query_classes names at least one class")
    try:
        return tuple(QueryClass(str(name)) for name in names)
    except ValueError as unknown:
        raise MalformedSweepPlanError(
            f"{path}: query_classes must come from {[item.value for item in QueryClass]}"
        ) from unknown


def _integers(document: Mapping[str, object], key: str, path: Path) -> tuple[int, ...]:
    values = document.get(key)
    if not isinstance(values, list) or not values:
        raise MalformedSweepPlanError(f"{path}: {key} is a non-empty list of integers")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise MalformedSweepPlanError(f"{path}: {key} holds something that is not an integer")
    return tuple(value for value in values if isinstance(value, int))


def _text(document: Mapping[str, object], key: str, path: Path) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MalformedSweepPlanError(f"{path}: {key} is required and must be text")
    return value
