"""The build pipeline end to end on the fixture, and the verifier that audits what it wrote.

Fixture arithmetic: 36 events, 9 of them attack, so the native event-level ratio is 1 / 4. A rung
of 12 aims at 3 attack events and 9 benign; a rung of 24 at 6 and 18; a rung of 36 is everything.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.drain3_template_miner import Drain3Options, Drain3TemplateMiner
from bakeoff.adapters.duckdb_parquet_event_store import DuckDbParquetEventStore
from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.application.corpus_build import (
    CorpusBuildOptions,
    build_corpus_rungs,
    verify_corpus_rungs,
)
from bakeoff.application.ports import EventStore
from bakeoff.domain.bedrock import BedrockRequirement
from bakeoff.domain.errors import CorpusNotAvailableError, SliceAlreadyWrittenError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants

RUNGS = (12, 24, 36)


@pytest.fixture
def options(protocol: ProtocolConstants) -> CorpusBuildOptions:
    return CorpusBuildOptions.from_protocol(
        protocol, corpus_id="fixture", rung_sizes=RUNGS, manifest_hash="fixture-manifest"
    )


@pytest.fixture
def miner(protocol: ProtocolConstants) -> Drain3TemplateMiner:
    return Drain3TemplateMiner(Drain3Options.from_protocol(protocol), protocol.template_masks)


@pytest.fixture
def corpus_directory(fixture_root: Path) -> Path:
    return fixture_root / "corpus"


def test_the_options_take_seed_and_session_rules_from_the_protocol(
    protocol: ProtocolConstants, options: CorpusBuildOptions
) -> None:
    assert options.subsample_seed == protocol.require_integer("corpus.subsample_seed")
    assert options.session_key_names == protocol.require_texts("chunking.session_window_key")
    assert options.inactivity_split_minutes == protocol.require_integer(
        "chunking.session_inactivity_split_minutes"
    )


def test_every_requested_rung_is_written_with_its_own_slice(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    store = InMemoryEventStore()

    slices = build_corpus_rungs(FixtureCorpusLoader(), corpus_directory, miner, store, options)

    assert [corpus_slice.rung_size for corpus_slice in slices] == list(RUNGS)
    for corpus_slice in slices:
        assert corpus_slice.corpus_id == "fixture"
        assert corpus_slice.manifest_hash == "fixture-manifest"
        assert store.event_count(corpus_slice) == corpus_slice.event_count


def test_the_largest_rung_holds_the_whole_corpus(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    store = InMemoryEventStore()

    slices = build_corpus_rungs(FixtureCorpusLoader(), corpus_directory, miner, store, options)

    everything = list(store.read(slices[-1]))
    assert len(everything) == 36
    assert sum(event.is_attack_labelled for event in everything) == 9


def test_stored_events_carry_a_template_field_and_keep_their_raw_text(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    store = InMemoryEventStore()
    originals = {event.event_id: event for event in FixtureCorpusLoader().load(corpus_directory)}

    slices = build_corpus_rungs(FixtureCorpusLoader(), corpus_directory, miner, store, options)

    for stored in store.read(slices[0]):
        assert stored.template_id is not None
        assert stored.raw_line == originals[stored.event_id].raw_line
        assert stored.message == originals[stored.event_id].message


def test_building_twice_with_the_same_seed_writes_identical_rungs(
    corpus_directory: Path, protocol: ProtocolConstants, options: CorpusBuildOptions
) -> None:
    def build() -> tuple[EventStore, tuple[CorpusSlice, ...]]:
        store = InMemoryEventStore()
        miner = Drain3TemplateMiner(Drain3Options.from_protocol(protocol), protocol.template_masks)
        return store, build_corpus_rungs(
            FixtureCorpusLoader(), corpus_directory, miner, store, options
        )

    first_store, first_slices = build()
    second_store, second_slices = build()

    assert first_slices == second_slices
    for corpus_slice in first_slices:
        assert list(first_store.read(corpus_slice)) == list(second_store.read(corpus_slice))


def test_a_rebuild_over_one_existing_rung_writes_none_of_the_others(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    """A written slice cannot be taken back, so a half-new rung set must never be produced."""
    store = InMemoryEventStore()
    built = build_corpus_rungs(
        FixtureCorpusLoader(), corpus_directory, miner, InMemoryEventStore(), options
    )
    occupied = next(corpus_slice for corpus_slice in built if corpus_slice.rung_size == 24)
    store.write(
        occupied, list(FixtureCorpusLoader().load(corpus_directory))[: occupied.event_count]
    )

    with pytest.raises(SliceAlreadyWrittenError):
        build_corpus_rungs(FixtureCorpusLoader(), corpus_directory, miner, store, options)

    smallest = next(corpus_slice for corpus_slice in built if corpus_slice.rung_size == 12)
    with pytest.raises(CorpusNotAvailableError):
        store.event_count(smallest)


def test_the_verifier_passes_what_the_builder_wrote(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    store = InMemoryEventStore()
    slices = build_corpus_rungs(FixtureCorpusLoader(), corpus_directory, miner, store, options)

    report = verify_corpus_rungs(FixtureCorpusLoader(), corpus_directory, store, slices, options)

    assert report.passed, report.violations
    assert report.checked_rung_sizes == RUNGS


def test_the_verifier_names_a_rung_that_cuts_a_session_in_half(
    corpus_directory: Path, options: CorpusBuildOptions
) -> None:
    events = list(FixtureCorpusLoader().load(corpus_directory))
    # dave's two sudo lines, auth:12 and process:8, are one session; keep one and drop the other.
    torn = [event for event in events if event.event_id != "process:8"]
    store = InMemoryEventStore()
    torn_slice = CorpusSlice("fixture", 36, options.subsample_seed, "fixture-manifest", len(torn))
    store.write(torn_slice, torn)

    report = verify_corpus_rungs(
        FixtureCorpusLoader(), corpus_directory, store, [torn_slice], options
    )

    assert not report.passed
    assert {violation.rule for violation in report.violations} >= {"SubsampleDrawsWholeUnits"}


def test_the_verifier_names_a_small_rung_that_is_not_inside_the_larger_one(
    corpus_directory: Path, options: CorpusBuildOptions
) -> None:
    events = list(FixtureCorpusLoader().load(corpus_directory))
    store = InMemoryEventStore()
    small = CorpusSlice("fixture", 12, options.subsample_seed, "fixture-manifest", 10)
    large = CorpusSlice("fixture", 24, options.subsample_seed, "fixture-manifest", 24)
    store.write(small, events[:10])
    store.write(large, events[10:34])  # shares nothing with the small rung

    report = verify_corpus_rungs(
        FixtureCorpusLoader(), corpus_directory, store, [small, large], options
    )

    assert "RungsAreNested" in {violation.rule for violation in report.violations}


def test_the_verifier_names_a_rung_with_the_wrong_anomaly_ratio(
    corpus_directory: Path, options: CorpusBuildOptions
) -> None:
    events = list(FixtureCorpusLoader().load(corpus_directory))
    benign_only = [event for event in events if not event.is_attack_labelled][:12]
    store = InMemoryEventStore()
    skewed = CorpusSlice("fixture", 12, options.subsample_seed, "fixture-manifest", 12)
    store.write(skewed, benign_only)

    report = verify_corpus_rungs(FixtureCorpusLoader(), corpus_directory, store, [skewed], options)

    assert "AnomalyRatioIsNative" in {violation.rule for violation in report.violations}


@pytest.mark.parametrize("backend", ["in_memory", "duckdb_parquet"])
def test_the_whole_pipeline_runs_on_fixtures_in_under_a_second(
    backend: str,
    tmp_path: Path,
    corpus_directory: Path,
    miner: Drain3TemplateMiner,
    options: CorpusBuildOptions,
) -> None:
    store: EventStore = (
        InMemoryEventStore() if backend == "in_memory" else DuckDbParquetEventStore(tmp_path)
    )
    started = time.perf_counter()

    slices = build_corpus_rungs(FixtureCorpusLoader(), corpus_directory, miner, store, options)
    report = verify_corpus_rungs(FixtureCorpusLoader(), corpus_directory, store, slices, options)

    assert report.passed
    assert time.perf_counter() - started < 1.0


def test_events_are_not_mutated_by_the_build(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    before: list[NormalizedEvent] = list(FixtureCorpusLoader().load(corpus_directory))

    build_corpus_rungs(
        FixtureCorpusLoader(), corpus_directory, miner, InMemoryEventStore(), options
    )

    assert before == list(FixtureCorpusLoader().load(corpus_directory))


def test_bedrock_is_present_at_the_rung_it_is_required_from_and_every_larger_one(
    corpus_directory: Path, miner: Drain3TemplateMiner, options: CorpusBuildOptions
) -> None:
    """auth:19 sits in step T1110.001 (auth:19, auth:20); auth:12 in the dave sudo session
    (auth:12, process:8). A unit is drawn whole, so pinning one event brings its whole unit."""
    bedrock = (BedrockRequirement("auth:19", 12), BedrockRequirement("auth:12", 24))
    store = InMemoryEventStore()

    slices = build_corpus_rungs(
        FixtureCorpusLoader(), corpus_directory, miner, store, replace(options, bedrock=bedrock)
    )

    held = {
        corpus_slice.rung_size: {event.event_id for event in store.read(corpus_slice)}
        for corpus_slice in slices
    }
    assert {"auth:19", "auth:20"} <= held[12]
    assert {"auth:19", "auth:20", "auth:12", "process:8"} <= held[24]
    assert {"auth:19", "auth:20", "auth:12", "process:8"} <= held[36]
