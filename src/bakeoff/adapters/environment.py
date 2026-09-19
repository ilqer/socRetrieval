"""Facts about the machine and the checkout that every run manifest has to record."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

_DIGEST_CHUNK_BYTES = 1 << 20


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
