"""The tuning/reporting split as a small versioned JSON file, part of the ground truth.

The file records the seed and share it was drawn with, and one assignment per query. `corpus`,
`class` and `cluster_id` are written for whoever reviews the file and are never read back: the
queries themselves are the authority on what a query's cluster is.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from bakeoff.domain.errors import MalformedSplitFileError, SplitAlreadyDrawnError
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.query_split import QuerySplit, SplitRole

SPLIT_FORMAT_VERSION: Final = 1


def write_query_split(
    path: Path,
    split: QuerySplit,
    queries: Iterable[EvaluationQuery],
    protocol_version: str,
) -> None:
    """Writes the split, and refuses if the file exists: it is drawn once and never redrawn."""
    ordered = sorted(
        queries, key=lambda query: (query.corpus_id, query.query_class.value, query.query_id)
    )
    document = {
        "format_version": SPLIT_FORMAT_VERSION,
        "protocol_version": protocol_version,
        "seed": split.seed,
        "tuning_share": split.tuning_share,
        "assignments": [
            {
                "query_id": query.query_id,
                "corpus": query.corpus_id,
                "class": query.query_class.value,
                "cluster_id": query.cluster_id,
                "role": split.role_of(query).value,
            }
            for query in ordered
        ],
    }
    # Serialised before any file exists, and published by rename, so a failure part-way through
    # leaves no split behind: a truncated file would block the redraw and could not be read.
    text = json.dumps(document, indent=2) + "\n"
    if path.exists():
        raise SplitAlreadyDrawnError(
            f"{path} already holds a split; it is drawn once and never redrawn"
        )
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(text, encoding="utf-8", newline="\n")  # byte-identical on every OS
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read_query_split(path: Path) -> QuerySplit:
    try:
        document = json.loads(path.read_text())
    except json.JSONDecodeError as malformed:
        raise MalformedSplitFileError(f"{path}: not JSON ({malformed.msg})") from None
    if not isinstance(document, dict):
        raise MalformedSplitFileError(f"{path}: the split must be a JSON object")
    if document.get("format_version") != SPLIT_FORMAT_VERSION:
        raise MalformedSplitFileError(
            f"{path}: format_version must be {SPLIT_FORMAT_VERSION}, "
            f"got {document.get('format_version')!r}"
        )
    seed = document.get("seed")
    share = document.get("tuning_share")
    assignments = document.get("assignments")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise MalformedSplitFileError(f"{path}: seed must be an integer")
    if isinstance(share, bool) or not isinstance(share, int | float):
        raise MalformedSplitFileError(f"{path}: tuning_share must be a number")
    if not isinstance(assignments, list):
        raise MalformedSplitFileError(f"{path}: assignments must be a list")
    return QuerySplit(seed=seed, tuning_share=float(share), roles=_read_roles(path, assignments))


def _read_roles(path: Path, assignments: list[object]) -> dict[str, SplitRole]:
    roles: dict[str, SplitRole] = {}
    for entry in assignments:
        if not isinstance(entry, dict):
            raise MalformedSplitFileError(f"{path}: every assignment must be an object")
        query_id = entry.get("query_id")
        role_name = entry.get("role")
        if not isinstance(query_id, str) or not isinstance(role_name, str):
            raise MalformedSplitFileError(f"{path}: an assignment needs a query_id and a role")
        if query_id in roles:
            raise MalformedSplitFileError(f"{path}: {query_id} is assigned twice")
        roles[query_id] = _role_named(path, role_name)
    return roles


def _role_named(path: Path, name: str) -> SplitRole:
    for role in SplitRole:
        if role.value == name:
            return role
    raise MalformedSplitFileError(
        f"{path}: role {name!r} is not one of {[role.value for role in SplitRole]}"
    )
