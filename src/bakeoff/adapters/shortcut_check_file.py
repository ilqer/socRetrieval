"""The shortcut check as a small versioned JSON file: written by `gold shortcuts` on the machine
that holds the corpus, and read by `report tables --shortcut-check` wherever tables are written.

S3 and S4 read every event of a rung, and the laptop holds no corpus, so the check travels beside
the run directories the way the split does. It holds measurements only. The flag S3 is judged
against is read from the protocol by whoever reads the file, so one threshold is never written in
two places. Each rung records the slice it was read from, so a reader can see which build it
describes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError, MalformedShortcutCheckFileError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.shortcut_check import (
    GroundTruthShortcutCheck,
    RungShortcutCheck,
    SingleFieldProbe,
)

SHORTCUT_CHECK_FORMAT_VERSION: Final = 1


def write_shortcut_check(path: Path, check: GroundTruthShortcutCheck) -> None:
    """Published by rename, so a failure part-way through leaves the previous file or none."""
    document = {
        "format_version": SHORTCUT_CHECK_FORMAT_VERSION,
        "protocol_version": check.protocol_version,
        "corpus": check.corpus_id,
        "rungs": [
            {
                "rung_size": rung.rung_size,
                "subsample_seed": rung.corpus_slice.subsample_seed,
                "manifest_hash": rung.corpus_slice.manifest_hash,
                "event_count": rung.corpus_slice.event_count,
                "single_field_probe": {
                    "train_share": rung.single_field_probe.train_share,
                    "judged_event_count": rung.single_field_probe.judged_event_count,
                    "no_field_accuracy": rung.single_field_probe.no_field_accuracy,
                    "accuracy_by_field_name": dict(rung.single_field_probe.accuracy_by_field_name),
                },
                "leaked_terms_by_query_id": {
                    query_id: list(terms)
                    for query_id, terms in sorted(rung.leaked_terms_by_query_id.items())
                },
            }
            for rung in check.rungs
        ],
    }
    text = json.dumps(document, indent=2) + "\n"
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(text, encoding="utf-8", newline="\n")  # byte-identical on every OS
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read_shortcut_check(path: Path) -> GroundTruthShortcutCheck:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as unreadable:
        raise MalformedShortcutCheckFileError(f"{path}: {unreadable}") from unreadable
    except json.JSONDecodeError as malformed:
        raise MalformedShortcutCheckFileError(f"{path}: not JSON ({malformed.msg})") from None
    if not isinstance(document, dict):
        raise MalformedShortcutCheckFileError(f"{path}: the check must be a JSON object")
    if document.get("format_version") != SHORTCUT_CHECK_FORMAT_VERSION:
        raise MalformedShortcutCheckFileError(
            f"{path}: format_version must be {SHORTCUT_CHECK_FORMAT_VERSION}, "
            f"got {document.get('format_version')!r}"
        )
    corpus_id = _text(document, "corpus", path)
    rungs = document.get("rungs")
    if not isinstance(rungs, list):
        raise MalformedShortcutCheckFileError(f"{path}: rungs must be a list")
    try:
        return GroundTruthShortcutCheck(
            corpus_id=corpus_id,
            protocol_version=_text(document, "protocol_version", path),
            rungs=tuple(_rung(entry, corpus_id, path) for entry in rungs),
        )
    except InvalidConfigurationError as inconsistent:
        raise MalformedShortcutCheckFileError(f"{path}: {inconsistent}") from inconsistent


def _rung(entry: object, corpus_id: str, path: Path) -> RungShortcutCheck:
    if not isinstance(entry, dict):
        raise MalformedShortcutCheckFileError(f"{path}: every rung must be an object")
    probe = entry.get("single_field_probe")
    if not isinstance(probe, dict):
        raise MalformedShortcutCheckFileError(f"{path}: a rung needs a single_field_probe object")
    return RungShortcutCheck(
        corpus_slice=CorpusSlice(
            corpus_id=corpus_id,
            rung_size=_integer(entry, "rung_size", path),
            subsample_seed=_integer(entry, "subsample_seed", path),
            manifest_hash=_text(entry, "manifest_hash", path),
            event_count=_integer(entry, "event_count", path),
        ),
        single_field_probe=SingleFieldProbe(
            train_share=_number(probe, "train_share", path),
            judged_event_count=_integer(probe, "judged_event_count", path),
            no_field_accuracy=_number(probe, "no_field_accuracy", path),
            accuracy_by_field_name=_numbers_by_name(probe, "accuracy_by_field_name", path),
        ),
        leaked_terms_by_query_id=_terms_by_query_id(entry, path),
    )


def _terms_by_query_id(entry: Mapping[str, object], path: Path) -> dict[str, tuple[str, ...]]:
    declared = entry.get("leaked_terms_by_query_id")
    if not isinstance(declared, dict):
        raise MalformedShortcutCheckFileError(
            f"{path}: leaked_terms_by_query_id must map each query to its terms"
        )
    terms_by_query_id: dict[str, tuple[str, ...]] = {}
    for query_id, terms in declared.items():
        if not isinstance(terms, list) or not all(isinstance(term, str) for term in terms):
            raise MalformedShortcutCheckFileError(
                f"{path}: the terms of {query_id} must be a list of text"
            )
        terms_by_query_id[str(query_id)] = tuple(terms)
    return terms_by_query_id


def _numbers_by_name(document: Mapping[str, object], key: str, path: Path) -> dict[str, float]:
    declared = document.get(key)
    if not isinstance(declared, dict):
        raise MalformedShortcutCheckFileError(f"{path}: {key} must map each name to a number")
    return {str(name): _number(declared, name, path) for name in declared}


def _text(document: Mapping[str, object], key: str, path: Path) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value:
        raise MalformedShortcutCheckFileError(f"{path}: {key} must be text, got {value!r}")
    return value


def _integer(document: Mapping[str, object], key: str, path: Path) -> int:
    value = document.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise MalformedShortcutCheckFileError(f"{path}: {key} must be an integer, got {value!r}")
    return value


def _number(document: Mapping[str, object], key: str, path: Path) -> float:
    value = document.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MalformedShortcutCheckFileError(f"{path}: {key} must be a number, got {value!r}")
    return float(value)
