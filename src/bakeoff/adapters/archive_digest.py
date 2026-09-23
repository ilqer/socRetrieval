"""The digest of a corpus's downloaded archives, reproducible with the standard tools.

It is the SHA-256 of what `shasum -a 256 <archives> | shasum -a 256` hashes (`sha256sum` on
Linux): one `<hex>  <name>` line per archive, in name order. So the pinned value can be checked on
any machine without this repository, and two machines holding it hold byte-identical archives.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

_CHUNK_BYTES: Final = 1 << 20


def matching_archives(directory: Path, archive_filter: str) -> tuple[Path, ...]:
    """The files `archive_filter` names: one or more globs or file names, separated by spaces."""
    return tuple(
        sorted(
            {path for pattern in archive_filter.split() for path in directory.glob(pattern)},
            key=lambda path: path.name,
        )
    )


def archive_set_digest(archives: tuple[Path, ...]) -> str:
    listing = "".join(f"{_file_digest(archive)}  {archive.name}\n" for archive in archives)
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
