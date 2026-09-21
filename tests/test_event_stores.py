"""One contract, two implementations: Parquet over DuckDB, and the in-memory test double."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from bakeoff.adapters.duckdb_parquet_event_store import EVENT_COLUMNS, DuckDbParquetEventStore
from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.application.ports import EventStore
from bakeoff.domain.errors import (
    CorpusNotAvailableError,
    InvalidConfigurationError,
    SliceAlreadyWrittenError,
)
from bakeoff.domain.events import (
    NORMALISED_FIELD_NAMES,
    CorpusSlice,
    EventLabels,
    EventTemplate,
    NormalizedEvent,
)

type StoreFactory = Callable[[], EventStore]


@pytest.fixture(params=["in_memory", "duckdb_parquet"])
def store_factory(request: pytest.FixtureRequest, tmp_path: Path) -> StoreFactory:
    if request.param == "in_memory":
        return InMemoryEventStore
    return lambda: DuckDbParquetEventStore(tmp_path)


@pytest.fixture
def store(store_factory: StoreFactory) -> EventStore:
    return store_factory()


@pytest.fixture(scope="module")
def events(fixture_root: Path) -> tuple[NormalizedEvent, ...]:
    loaded = tuple(FixtureCorpusLoader().load(fixture_root / "corpus"))
    return tuple(
        replace(
            event,
            template_id="t-login" if "Accepted" in event.message else None,
            template=EventTemplate(text="Accepted password for <*>", parameters=("alice", "sshd"))
            if "Accepted" in event.message
            else None,
        )
        for event in loaded
    )


def slice_of(
    events: tuple[NormalizedEvent, ...], rung_size: int = 36, seed: int = 7
) -> CorpusSlice:
    return CorpusSlice(
        corpus_id="fixture",
        rung_size=rung_size,
        subsample_seed=seed,
        manifest_hash="abc123",
        event_count=len(events),
    )


def test_what_is_written_reads_back_identical_and_in_time_order(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    store.write(slice_of(events), reversed(events))

    assert tuple(store.read(slice_of(events))) == events


def test_labels_and_template_identifiers_survive_the_round_trip(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    store.write(slice_of(events), events)

    read_back = {event.event_id: event for event in store.read(slice_of(events))}

    assert read_back["auth:19"].labels == EventLabels(run_id="r1", step_label="T1110.001")
    assert read_back["auth:1"].labels is None
    assert read_back["auth:1"].template_id == "t-login"
    assert read_back["auth:2"].template_id is None


def test_the_template_text_and_its_parameters_survive_the_round_trip(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    """Both template render profiles read these columns; phase 1 stored the identifier alone."""
    store.write(slice_of(events), events)

    read_back = {event.event_id: event for event in store.read(slice_of(events))}

    assert read_back["auth:1"].template == EventTemplate(
        text="Accepted password for <*>", parameters=("alice", "sshd")
    )
    assert read_back["auth:2"].template is None


def test_the_event_count_is_reported_without_reading_every_event(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    store.write(slice_of(events), events)

    assert store.event_count(slice_of(events)) == 36


def test_reading_a_slice_that_was_never_written_is_an_unavailable_corpus(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    with pytest.raises(CorpusNotAvailableError):
        list(store.read(slice_of(events)))
    with pytest.raises(CorpusNotAvailableError):
        store.event_count(slice_of(events))


def test_a_written_slice_is_immutable(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    store.write(slice_of(events), events)

    with pytest.raises(SliceAlreadyWrittenError):
        store.write(slice_of(events), events)


def test_a_slice_that_claims_the_wrong_event_count_is_refused_and_leaves_nothing_behind(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    claiming_too_many = replace(slice_of(events), rung_size=100, event_count=40)

    with pytest.raises(InvalidConfigurationError):
        store.write(claiming_too_many, events)
    with pytest.raises(CorpusNotAvailableError):
        list(store.read(claiming_too_many))


def test_a_write_that_fails_midway_leaves_no_readable_slice(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    def breaks_after_ten() -> Iterator[NormalizedEvent]:
        yield from events[:10]
        raise RuntimeError("the source went away")

    with pytest.raises(RuntimeError):
        store.write(slice_of(events), breaks_after_ten())

    with pytest.raises(CorpusNotAvailableError):
        list(store.read(slice_of(events)))
    store.write(slice_of(events), events)  # and the slot is not poisoned
    assert store.event_count(slice_of(events)) == 36


def test_slices_differing_in_rung_or_seed_are_stored_separately(
    store: EventStore, events: tuple[NormalizedEvent, ...]
) -> None:
    store.write(slice_of(events, rung_size=36, seed=7), events)
    store.write(slice_of(events[:10], rung_size=12, seed=7), events[:10])
    store.write(slice_of(events, rung_size=36, seed=8), events)

    assert store.event_count(slice_of(events, rung_size=36, seed=7)) == 36
    assert store.event_count(slice_of(events[:10], rung_size=12, seed=7)) == 10
    assert store.event_count(slice_of(events, rung_size=36, seed=8)) == 36


def test_the_parquet_columns_are_the_one_field_list_plus_the_structural_columns(
    tmp_path: Path, events: tuple[NormalizedEvent, ...]
) -> None:
    """Storage schema derives from NORMALISED_FIELD_NAMES so the field list has one home.

    The structural columns are the ones a predicate may not name: the labels and the template a
    render profile reads. Widening that set silently would widen the authored query schema.
    """
    store = DuckDbParquetEventStore(tmp_path)
    store.write(slice_of(events), events)

    (parquet_file,) = tmp_path.glob("*.parquet")
    described = duckdb.connect().execute(f"DESCRIBE SELECT * FROM '{parquet_file}'").fetchall()
    columns = tuple(row[0] for row in described)

    assert columns == EVENT_COLUMNS
    assert set(NORMALISED_FIELD_NAMES) <= set(columns)
    assert set(columns) - set(NORMALISED_FIELD_NAMES) == {
        "label_run_id",
        "label_step_label",
        "template_text",
        "template_parameters",
    }


def test_a_committed_write_leaves_only_the_final_file(
    tmp_path: Path, events: tuple[NormalizedEvent, ...]
) -> None:
    DuckDbParquetEventStore(tmp_path).write(slice_of(events), events)

    assert [path.suffix for path in tmp_path.iterdir()] == [".parquet"]


def test_a_second_store_over_the_same_directory_sees_what_the_first_wrote(
    tmp_path: Path, events: tuple[NormalizedEvent, ...]
) -> None:
    DuckDbParquetEventStore(tmp_path).write(slice_of(events), events)

    assert tuple(DuckDbParquetEventStore(tmp_path).read(slice_of(events))) == events


def test_a_store_root_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CorpusNotAvailableError):
        DuckDbParquetEventStore(tmp_path / "absent")
