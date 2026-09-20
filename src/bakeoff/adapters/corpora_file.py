"""Parses config/corpora.toml. The manifest describes corpora; it never fetches one."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from bakeoff.domain.errors import InvalidConfigurationError

CORPORA_FILE_NAME = "corpora.toml"
UNPINNED_DIGEST = "pending"


@dataclass(frozen=True, slots=True)
class CorpusManifestEntry:
    """What config/corpora.toml says about one corpus, before anything is downloaded."""

    key: str
    name: str
    version: str
    role: str
    rungs: tuple[int, ...]
    record_id: str
    url: str
    licence: str
    compressed_bytes: int
    sha256: str
    requires_registration: bool
    archive_filter: str = ""
    registration_instructions: str = ""

    @property
    def is_digest_pinned(self) -> bool:
        return self.sha256 != UNPINNED_DIGEST

    @property
    def may_enter_a_recorded_run(self) -> bool:
        """A corpus whose digest is unpinned cannot be part of a reproducible config hash."""
        return self.is_digest_pinned


def load_corpus_manifest(config_directory: Path) -> tuple[CorpusManifestEntry, ...]:
    path = config_directory / CORPORA_FILE_NAME
    if not path.is_file():
        raise InvalidConfigurationError(f"{path} does not exist")
    with path.open("rb") as handle:
        document = tomllib.load(handle)
    corpora = document.get("corpora")
    if not isinstance(corpora, dict):
        raise InvalidConfigurationError(f"{path} defines no [corpora] section")
    return tuple(_to_entry(key, body) for key, body in sorted(corpora.items()))


def primary_corpus(manifest: tuple[CorpusManifestEntry, ...]) -> CorpusManifestEntry:
    for entry in manifest:
        if entry.role == "primary":
            return entry
    raise InvalidConfigurationError("the corpus manifest names no primary corpus")


def _to_entry(key: str, body: Mapping[str, object]) -> CorpusManifestEntry:
    return CorpusManifestEntry(
        key=key,
        name=str(body["name"]),
        version=str(body["version"]),
        role=str(body["role"]),
        rungs=_rungs(body.get("rungs")),
        record_id=str(body["record_id"]),
        url=str(body["url"]),
        licence=str(body["licence"]),
        compressed_bytes=int(str(body["compressed_bytes"])),
        sha256=str(body["sha256"]),
        requires_registration=bool(body["requires_registration"]),
        archive_filter=str(body.get("archive_filter", "")),
        registration_instructions=str(body.get("registration_instructions", "")),
    )


def _rungs(declared: object) -> tuple[int, ...]:
    if declared is None:
        return ()
    if not isinstance(declared, list):
        raise InvalidConfigurationError(f"rungs must be a list, got {type(declared).__name__}")
    return tuple(rung for rung in declared if isinstance(rung, int))
