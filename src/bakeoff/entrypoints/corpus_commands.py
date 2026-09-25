"""`bakeoff corpus fetch | build | verify`. Every one refuses to run without a data root."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from bakeoff.adapters.archive_digest import archive_set_digest, matching_archives
from bakeoff.adapters.corpora_file import CorpusManifestEntry
from bakeoff.adapters.duckdb_parquet_event_store import DuckDbParquetEventStore
from bakeoff.adapters.environment import resolve_data_root
from bakeoff.adapters.query_record import read_query_file
from bakeoff.application.corpus_build import (
    CorpusBuildOptions,
    build_corpus_rungs,
    verify_corpus_rungs,
)
from bakeoff.application.ports import CorpusLoader, EventStore, TemplateMiner
from bakeoff.domain.bedrock import bedrock_digest, bedrock_requirements
from bakeoff.domain.errors import (
    ChecksumMismatchError,
    CorpusNotAvailableError,
    InvalidConfigurationError,
)
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.entrypoints.compose import (
    FIXTURE_CORPUS_ID,
    TEMPLATE_MINING_CHOICES,
    Composition,
    corpus_source,
    template_miner,
)
from bakeoff.entrypoints.listed_arguments import comma_separated

EVENT_STORE_DIRECTORY_NAME = "events"


def register_corpus_commands(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    corpus = subcommands.add_parser("corpus", help="fetch, build and verify corpus rungs")
    actions = corpus.add_subparsers(dest="action", required=True)

    fetch = actions.add_parser("fetch", help="say what to download and where to put it")
    add_shared_arguments(fetch)
    fetch.set_defaults(run=_fetch)

    for name, run, description in (
        ("build", _build, "cut nested rungs from a corpus into the event store"),
        ("verify", _verify, "audit stored rungs against the corpus they were cut from"),
    ):
        command = actions.add_parser(name, help=description)
        add_shared_arguments(command)
        add_store_arguments(command)
        add_rung_arguments(command)
        command.set_defaults(run=run)


def add_store_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--store-root", type=Path, default=None, help="default: <data-root>/events"
    )
    command.add_argument("--rungs", default=None, help="comma-separated rung sizes")


def add_rung_arguments(command: argparse.ArgumentParser) -> None:
    """The arguments that decide which stored rungs a command is talking about."""
    command.add_argument("--template-mining", choices=TEMPLATE_MINING_CHOICES, default="drain3")
    command.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="ground-truth JSONL; its bedrock is pinned into the rungs and joins their identity",
    )


def add_shared_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--corpus", required=True, help="a key from config/corpora.toml, or fixture"
    )
    command.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="an existing directory; or set BAKEOFF_DATA_ROOT",
    )


def _fetch(composition: Composition, arguments: argparse.Namespace) -> int:
    data_root = resolve_data_root(arguments.data_root)
    if arguments.corpus == FIXTURE_CORPUS_ID:
        print("the fixture corpus is committed to the repository; there is nothing to fetch")
        return 0
    entry = next((entry for entry in composition.corpora if entry.key == arguments.corpus), None)
    if entry is None:
        raise CorpusNotAvailableError(
            f"config/corpora.toml declares no corpus {arguments.corpus!r}"
        )
    destination = data_root / entry.key
    print(f"{entry.name} {entry.version} ({entry.licence})")
    print(f"  source       {entry.url}")
    print(f"  files        {entry.archive_filter or 'see the record'}")
    print(f"  compressed   {entry.compressed_bytes:,} bytes")
    print(
        f"  place under  {destination} ({'present' if destination.is_dir() else 'not yet there'})"
    )
    digest_status = "pinned" if entry.is_digest_pinned else "pending, so not yet reproducible"
    print(f"  digest       {digest_status}")
    if entry.requires_registration:
        print(f"  registration {entry.registration_instructions}")
    print("this command never downloads; fetch the files by hand and place them at the path above")
    _check_placed_archives(entry, destination)
    return 0


def _check_placed_archives(entry: CorpusManifestEntry, destination: Path) -> None:
    """Digests whatever archives are already placed: printed for pinning while the manifest says
    pending, and refused when it differs from a pinned value, since a different archive yields
    different events under the same identifiers."""
    archives = matching_archives(destination, entry.archive_filter) if destination.is_dir() else ()
    if not archives:
        return
    digest = archive_set_digest(archives)
    print(f"placed: {len(archives)} archives, digest {digest}")
    if not entry.is_digest_pinned:
        print(f'pin it: set sha256 = "{digest}" under [corpora.{entry.key}] in config/corpora.toml')
        return
    if digest != entry.sha256:
        raise ChecksumMismatchError(
            f"{entry.key}: the placed archives digest to {digest}, but config/corpora.toml pins "
            f"{entry.sha256}"
        )
    print("the placed archives match the pinned digest")


def _build(composition: Composition, arguments: argparse.Namespace) -> int:
    plan = plan_corpus_work(composition, arguments)
    slices = build_corpus_rungs(
        plan.loader, plan.corpus_directory, plan.miner, plan.store, plan.options
    )
    for corpus_slice in slices:
        print(f"rung {corpus_slice.rung_size}: {corpus_slice.event_count} events")
    return 0


def _verify(composition: Composition, arguments: argparse.Namespace) -> int:
    plan = plan_corpus_work(composition, arguments)
    report = verify_corpus_rungs(
        plan.loader, plan.corpus_directory, plan.store, stored_slices(plan), plan.options
    )
    if report.passed:
        print(f"verification passed: rungs {', '.join(map(str, report.checked_rung_sizes))}")
        return 0
    for violation in report.violations:
        print(f"{violation.rule}: {violation.detail}")
    print(f"verification failed: {len(report.violations)} violations")
    return 1


@dataclass(frozen=True, slots=True)
class CorpusPlan:
    loader: CorpusLoader
    corpus_directory: Path
    miner: TemplateMiner
    store: EventStore
    options: CorpusBuildOptions
    queries: tuple[EvaluationQuery, ...]


def plan_corpus_work(composition: Composition, arguments: argparse.Namespace) -> CorpusPlan:
    data_root = resolve_data_root(arguments.data_root)
    source = corpus_source(arguments.corpus)
    miner = template_miner(arguments.template_mining, composition.protocol)
    store_root = arguments.store_root or data_root / EVENT_STORE_DIRECTORY_NAME
    store_root.mkdir(exist_ok=True)
    # The miner is part of a slice's identity: a build with and without Drain3 are different
    # corpora as far as any run is concerned and must never share a file.
    # So is the bedrock: rungs pinned for one query set differ from rungs pinned for another, so
    # they must not share an identity, and no run may be handed the wrong one by accident.
    queries = _queries_for(arguments.queries, source.corpus_id)
    bedrock = bedrock_requirements(queries)
    identity = f"{composition.reference_run.corpus_manifest_hash}:{miner.configuration_hash}"
    if bedrock:
        identity += f":{bedrock_digest(bedrock)}"
    options = replace(
        CorpusBuildOptions.from_protocol(
            composition.protocol,
            corpus_id=source.corpus_id,
            rung_sizes=_rung_sizes(arguments.rungs, composition, arguments.corpus),
            manifest_hash=hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12],
        ),
        bedrock=bedrock,
    )
    return CorpusPlan(
        loader=source.loader,
        corpus_directory=data_root / source.subdirectory,
        miner=miner,
        store=DuckDbParquetEventStore(store_root),
        options=options,
        queries=queries,
    )


def _queries_for(queries_path: Path | None, corpus_id: str) -> tuple[EvaluationQuery, ...]:
    """The queries of one corpus; a query for another corpus pins nothing into this one's rungs."""
    if queries_path is None:
        return ()
    return tuple(query for query in read_query_file(queries_path) if query.corpus_id == corpus_id)


def _rung_sizes(requested: str | None, composition: Composition, corpus: str) -> tuple[int, ...]:
    if requested is not None:
        try:
            return tuple(int(size) for size in comma_separated(requested))
        except ValueError as malformed:
            raise InvalidConfigurationError(
                f"--rungs must be integers, got {requested!r}"
            ) from malformed
    declared = next((entry.rungs for entry in composition.corpora if entry.key == corpus), ())
    if not declared:
        raise InvalidConfigurationError(f"{corpus} declares no rungs; pass --rungs")
    return declared


def stored_slices(plan: CorpusPlan) -> tuple[CorpusSlice, ...]:
    """The slices a build of this plan wrote, each asked of the store for its event count."""
    return tuple(
        CorpusSlice(
            corpus_id=plan.options.corpus_id,
            rung_size=rung_size,
            subsample_seed=plan.options.subsample_seed,
            manifest_hash=plan.options.manifest_hash,
            event_count=_stored_count(plan, rung_size),
        )
        for rung_size in plan.options.rung_sizes
    )


def _stored_count(plan: CorpusPlan, rung_size: int) -> int:
    """Asks the store how many events a rung holds; the slice is only a key for the lookup."""
    lookup = CorpusSlice(
        corpus_id=plan.options.corpus_id,
        rung_size=rung_size,
        subsample_seed=plan.options.subsample_seed,
        manifest_hash=plan.options.manifest_hash,
        event_count=0,
    )
    return plan.store.event_count(lookup)
