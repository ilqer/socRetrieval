"""Facts about the machine and the checkout that every run manifest has to record."""

from __future__ import annotations

import hashlib
import os
import platform
from pathlib import Path

from bakeoff.domain.errors import CorpusNotAvailableError

DATA_ROOT_VARIABLE = "BAKEOFF_DATA_ROOT"
_DIGEST_CHUNK_BYTES = 1 << 20


def resolve_data_root(from_command_line: Path | None) -> Path:
    """The data root is always explicit: there is no default path to quietly write to.

    Corpora live on one machine only, so a command that fell back to a guess could write a corpus
    onto the development laptop.
    """
    data_root = from_command_line or (
        Path(os.environ[DATA_ROOT_VARIABLE]) if os.environ.get(DATA_ROOT_VARIABLE) else None
    )
    if data_root is None:
        raise CorpusNotAvailableError(
            f"no data root: pass --data-root or set {DATA_ROOT_VARIABLE} to an existing directory"
        )
    if not data_root.is_dir():
        raise CorpusNotAvailableError(f"the data root {data_root} does not exist")
    return data_root


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_DIGEST_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def short_file_digest(path: Path) -> str:
    return file_digest(path)[:16]


def hardware_profile() -> str:
    """Identifies the machine closely enough that timings from two of them are never pooled."""
    return "-".join(
        (
            platform.system().lower(),
            platform.machine().lower(),
            f"py{platform.python_version()}",
        )
    )
