"""The composition root: the one place that knows which concrete class fills which port.

Configuration resolves in exactly one order, stated once and implemented only here:
defaults, then config/protocol.toml, then the run configuration file, then the environment, then
command line flags. Components receive a finished, frozen object and never discover their own
settings.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from bakeoff import __version__
from bakeoff.adapters.corpora_file import (
    CORPORA_FILE_NAME,
    CorpusManifestEntry,
    load_corpus_manifest,
    primary_corpus,
)
from bakeoff.adapters.drain3_template_miner import Drain3Options, Drain3TemplateMiner
from bakeoff.adapters.environment import hardware_profile, short_file_digest
from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.no_op_template_miner import NoOpTemplateMiner
from bakeoff.adapters.protocol_file import load_protocol_constants
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.ports import Clock, CorpusLoader, TemplateMiner
from bakeoff.domain.errors import CorpusNotAvailableError, InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import UNRESOLVED, RunConfiguration

CONFIG_DIRECTORY_VARIABLE = "BAKEOFF_CONFIG_DIR"
LOCKFILE_NAME = "uv.lock"
REFERENCE_ARM_ID = "reference"
FIXTURE_CORPUS_ID = "fixture"
TEMPLATE_MINING_CHOICES = ("drain3", "none")


@dataclass(frozen=True, slots=True)
class Composition:
    """Everything a command needs, already wired."""

    project_root: Path
    config_directory: Path
    protocol: ProtocolConstants
    corpora: tuple[CorpusManifestEntry, ...]
    clock: Clock
    reference_run: RunConfiguration


def compose(config_directory: Path | None = None) -> Composition:
    resolved = resolve_config_directory(config_directory)
    protocol = load_protocol_constants(resolved)
    corpora = load_corpus_manifest(resolved)
    project_root = resolved.parent
    return Composition(
        project_root=project_root,
        config_directory=resolved,
        protocol=protocol,
        corpora=corpora,
        clock=SystemClock(),
        reference_run=reference_run_configuration(protocol, corpora, resolved, project_root),
    )


def resolve_config_directory(from_command_line: Path | None) -> Path:
    if from_command_line is not None:
        return from_command_line
    from_environment = os.environ.get(CONFIG_DIRECTORY_VARIABLE)
    if from_environment:
        return Path(from_environment)
    return Path(__file__).resolve().parents[3] / "config"


def reference_run_configuration(
    protocol: ProtocolConstants,
    corpora: tuple[CorpusManifestEntry, ...],
    config_directory: Path,
    project_root: Path,
) -> RunConfiguration:
    """A run configuration built from what is decided today.

    Fields a later phase must fill carry the unresolved placeholder rather than a plausible guess,
    so that `is_fully_resolved` can refuse to record a run that is not actually reproducible.
    """
    primary = primary_corpus(corpora)
    lockfile = project_root / LOCKFILE_NAME
    return RunConfiguration(
        corpus_id=primary.key,
        rung_size=min(protocol.require_integers("corpus.rung_sizes")),
        query_class=QueryClass.POINT_LOOKUP,
        arm_id=REFERENCE_ARM_ID,
        arm_options=MappingProxyType({}),
        generator_model_version=UNRESOLVED,
        prompt_template_id=UNRESOLVED,
        evidence_block_format=UNRESOLVED,
        generator_temperature=protocol.require_decimal("generator.temperature"),
        generator_max_output_tokens=protocol.require_integer("generator.max_output_tokens"),
        corpus_record_id=primary.record_id,
        corpus_manifest_hash=short_file_digest(config_directory / CORPORA_FILE_NAME),
        rung_manifest_hash=UNRESOLVED,
        subsample_seed=protocol.require_integer("corpus.subsample_seed"),
        normalisation_revision=__version__,
        template_miner_config_hash=protocol.template_miner_fingerprint(),
        evidence_ordering_rule=protocol.require_text("evidence.ordering"),
        per_event_token_cap=protocol.require_integer("evidence.per_event_token_cap"),
        hardware_profile=hardware_profile(),
        lockfile_hash=short_file_digest(lockfile) if lockfile.is_file() else UNRESOLVED,
    )


@dataclass(frozen=True, slots=True)
class CorpusSource:
    """A loader and where, under the data root, the files it reads are kept."""

    corpus_id: str
    loader: CorpusLoader
    subdirectory: str


_CORPUS_SOURCES: dict[str, Callable[[], CorpusSource]] = {
    FIXTURE_CORPUS_ID: lambda: CorpusSource(FIXTURE_CORPUS_ID, FixtureCorpusLoader(), "corpus"),
}


def corpus_source(corpus_id: str) -> CorpusSource:
    """Real corpora gain an entry here when their loader is written against real files."""
    try:
        return _CORPUS_SOURCES[corpus_id]()
    except KeyError as absent:
        raise CorpusNotAvailableError(
            f"no loader is implemented for corpus {corpus_id!r}; implemented: "
            f"{sorted(_CORPUS_SOURCES)}"
        ) from absent


def template_miner(choice: str, protocol: ProtocolConstants) -> TemplateMiner:
    if choice == "drain3":
        return Drain3TemplateMiner(Drain3Options.from_protocol(protocol), protocol.template_masks)
    if choice == "none":
        return NoOpTemplateMiner()
    raise InvalidConfigurationError(
        f"template mining must be one of {list(TEMPLATE_MINING_CHOICES)}, got {choice!r}"
    )
