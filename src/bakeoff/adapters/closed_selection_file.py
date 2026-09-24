"""A closed selection, as `run sweep --json` prints it and as it is read back.

Selection takes hours at the 100k rung and reporting takes minutes, so reporting can run again on
its own: to write a table the first report did not, or after a crash in reporting, or to put the
same winners to a generator in mode E. The same winners read the reporting split, and nothing
else does. This file is not a way to choose: the sweep refuses any configuration its plan never
offered, and editing the file by hand would be choosing on the reporting split by another name.

**A selection is pinned to what it was closed on** (`SelectionPin`): the corpus, a digest of the
plan file's parsed content, and a digest of the split file's parsed content. Parsed content, not
bytes, so a comment, a reformatted table or a checkout that turned line endings into CRLF is the
same plan; a changed option, rung or split assignment is not. A selection closed on another split
has read this split's reporting queries for tuning, and one closed on another plan chose among
configurations this plan may not offer, so either is refused rather than reported.

Files printed before the pin existed (2026-09-24) carry none of it. They are still read, but only
when the caller says so explicitly (`--allow-unpinned-selection`), and whatever reads one is told
which fields were missing, so nothing is taken on trust silently. Reporting such a selection again
never pins it: the output stays unpinned, because nothing proves where it was closed.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from bakeoff.adapters.sweep_plan_file import read_options
from bakeoff.domain.errors import (
    InvalidConfigurationError,
    MalformedSplitFileError,
    MalformedSweepPlanError,
    SelectionSplitViolationError,
)
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.sweep_plan import ClosedSelection, SelectedConfiguration

CORPUS_ID_KEY: Final = "corpus_id"
PLAN_DIGEST_KEY: Final = "plan_digest"
SPLIT_DIGEST_KEY: Final = "split_digest"
PIN_KEYS: Final = (CORPUS_ID_KEY, PLAN_DIGEST_KEY, SPLIT_DIGEST_KEY)


@dataclass(frozen=True, slots=True)
class SelectionPin:
    """What a selection was closed on."""

    corpus_id: str
    plan_digest: str
    split_digest: str


@dataclass(frozen=True, slots=True)
class RecordedSelection:
    """A closed selection as its file holds it, with whatever of the pin the file records."""

    source: Path
    chosen: tuple[SelectedConfiguration, ...]
    corpus_id: str | None
    plan_digest: str | None
    split_digest: str | None

    @property
    def missing_pin_keys(self) -> tuple[str, ...]:
        recorded = {
            CORPUS_ID_KEY: self.corpus_id,
            PLAN_DIGEST_KEY: self.plan_digest,
            SPLIT_DIGEST_KEY: self.split_digest,
        }
        return tuple(key for key in PIN_KEYS if recorded[key] is None)

    @property
    def pin(self) -> SelectionPin | None:
        """The whole pin, or None when the file lacks any of it."""
        if self.corpus_id is None or self.plan_digest is None or self.split_digest is None:
            return None
        return SelectionPin(self.corpus_id, self.plan_digest, self.split_digest)

    def describe_missing_pin(self) -> str:
        return (
            f"{self.source} records no {', '.join(self.missing_pin_keys)}, so nothing ties it to "
            "the plan, split and corpus it is used with; read anyway, as "
            "--allow-unpinned-selection asks"
        )


def pin_selection(corpus_id: str, plan_path: Path, split_path: Path) -> SelectionPin:
    """The pin a selection closed now, on this plan and this split, carries."""
    return SelectionPin(
        corpus_id=corpus_id,
        plan_digest=digest_plan_file(plan_path),
        split_digest=digest_split_file(split_path),
    )


def digest_plan_file(path: Path) -> str:
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as unreadable:
        raise MalformedSweepPlanError(f"{path}: {unreadable}") from unreadable
    try:
        return canonical_digest(document)
    except InvalidConfigurationError as undigestible:
        raise MalformedSweepPlanError(f"{path}: {undigestible}") from undigestible


def digest_split_file(path: Path) -> str:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as unreadable:
        raise MalformedSplitFileError(f"{path}: {unreadable}") from unreadable
    if not isinstance(document, Mapping):
        raise MalformedSplitFileError(f"{path}: the split must be a JSON object")
    return canonical_digest(document)


def render_closed_selection(
    selection: ClosedSelection, pin: SelectionPin | None, *, reported: bool
) -> str:
    """The JSON `read_closed_selection` reads back. Unpinned only when `pin` is None, which is
    for a selection read unpinned: a pin written here is a claim about where it was closed."""
    document: dict[str, object] = {
        "reported": reported,
        "selected": [
            {
                "arm_id": configuration.arm_id,
                "rung_size": configuration.rung_size,
                "query_class": configuration.query_class.value,
                "options": dict(configuration.options),
                "selection_metric": configuration.selection_metric,
                "selection_score": configuration.selection_score,
                "swept_configuration_count": configuration.swept_configuration_count,
            }
            for configuration in selection.chosen
        ],
    }
    if pin is not None:
        document |= {
            CORPUS_ID_KEY: pin.corpus_id,
            PLAN_DIGEST_KEY: pin.plan_digest,
            SPLIT_DIGEST_KEY: pin.split_digest,
        }
    return json.dumps(document, indent=2, sort_keys=True)


def read_closed_selection(path: Path) -> RecordedSelection:
    """Reads every configuration the file names, refusing the file rather than part of it."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as unreadable:
        raise MalformedSweepPlanError(f"{path}: {unreadable}") from unreadable
    if not isinstance(document, Mapping):
        raise MalformedSweepPlanError(f"{path}: a closed selection is a JSON object")
    selected = document.get("selected")
    if not isinstance(selected, list):
        raise MalformedSweepPlanError(f"{path}: a closed selection holds a 'selected' list")
    return RecordedSelection(
        source=path,
        chosen=tuple(_configuration(entry, path) for entry in selected),
        corpus_id=_optional_text(document, CORPUS_ID_KEY, path),
        plan_digest=_optional_text(document, PLAN_DIGEST_KEY, path),
        split_digest=_optional_text(document, SPLIT_DIGEST_KEY, path),
    )


def require_selection_closed_on(
    recorded: RecordedSelection,
    pin: SelectionPin,
    *,
    is_plan_compared: bool,
    is_unpinned_allowed: bool,
) -> ClosedSelection:
    """The selection, if it was closed on this corpus and split, and on this plan when asked.

    The plan is compared for `run sweep`, which reports the plan's own arms, and for a mode-E run
    of a plan whose arms were selected in mode R. A mode-E plan of arms with no ranked list reads
    no selection, so there is no plan of its to compare.
    """
    if recorded.missing_pin_keys and not is_unpinned_allowed:
        raise SelectionSplitViolationError(
            f"{recorded.source} records no {', '.join(recorded.missing_pin_keys)}, so nothing "
            "says which plan, split and corpus it was closed on; select again, or pass "
            "--allow-unpinned-selection to read it anyway"
        )
    differences = [
        f"{name} {recorded_value} where this run has {expected_value}"
        for name, recorded_value, expected_value, is_compared in (
            (CORPUS_ID_KEY, recorded.corpus_id, pin.corpus_id, True),
            (SPLIT_DIGEST_KEY, recorded.split_digest, pin.split_digest, True),
            (PLAN_DIGEST_KEY, recorded.plan_digest, pin.plan_digest, is_plan_compared),
        )
        if is_compared and recorded_value is not None and recorded_value != expected_value
    ]
    if differences:
        raise SelectionSplitViolationError(
            f"{recorded.source} was closed on something else: {'; '.join(differences)}"
        )
    return ClosedSelection(corpus_id=pin.corpus_id, chosen=recorded.chosen)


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


def _optional_text(document: Mapping[str, object], key: str, path: Path) -> str | None:
    if key not in document:
        return None
    return _text(document, key, path)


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
