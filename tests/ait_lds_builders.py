"""Writes small AIT-LDS testbed archives laid out exactly as the published ones are."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

DATASET_YAML = "name: processed_testbed\nstart: '2022-01-21T00:00:00'\nend: '2022-01-25T00:00:00'\n"


def write_testbed(
    corpus_directory: Path,
    testbed: str,
    logs: Mapping[str, Sequence[str]],
    labels: Mapping[str, Sequence[tuple[int, Sequence[str]]]] | None = None,
    dataset_yaml: str = DATASET_YAML,
) -> None:
    """One `<testbed>_no-pcaps.zip` laid out as the published archives are.

    `logs` maps a path under `gather/` to its lines; `labels` maps the same path to (line number,
    labels) pairs, written to the mirrored path under `labels/`.
    """
    corpus_directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(corpus_directory / f"{testbed}_no-pcaps.zip", "w") as archive:
        archive.writestr("dataset.yaml", dataset_yaml)
        for path, lines in logs.items():
            archive.writestr(f"gather/{path}", "".join(f"{line}\n" for line in lines))
        for path, labelled in (labels or {}).items():
            archive.writestr(
                f"labels/{path}",
                "".join(
                    json.dumps({"line": line, "labels": list(names), "rules": {}}) + "\n"
                    for line, names in labelled
                ),
            )
