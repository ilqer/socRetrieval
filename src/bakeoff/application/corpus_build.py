"""Builds the nested rungs of one corpus into an event store, and audits what was built."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from bakeoff.application.ports import CorpusLoader, EventStore, TemplateMiner
from bakeoff.application.rule_violation import RuleViolation
from bakeoff.application.template_annotation import assign_templates, learn_templates
from bakeoff.domain.bedrock import BedrockRequirement, pin_bedrock_units
from bakeoff.domain.errors import (
    CorpusNotAvailableError,
    RungNestingViolationError,
    SliceAlreadyWrittenError,
)
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.sampling_units import build_sampling_units
from bakeoff.domain.subsampling import (
    RungSelection,
    SamplingUnit,
    check_rungs_are_nested,
    subsample_preserving_anomaly_ratio,
)

RULE_RUNGS_ARE_NESTED = "RungsAreNested"
RULE_SUBSAMPLE_DRAWS_WHOLE_UNITS = "SubsampleDrawsWholeUnits"
RULE_ANOMALY_RATIO_IS_NATIVE = "AnomalyRatioIsNative"


@dataclass(frozen=True, slots=True)
class CorpusBuildOptions:
    corpus_id: str
    rung_sizes: tuple[int, ...]
    subsample_seed: int
    session_key_names: tuple[str, ...]
    inactivity_split_minutes: int
    maximum_unit_events: int
    manifest_hash: str
    pinned_unit_ids: tuple[str, ...] = ()
    bedrock: tuple[BedrockRequirement, ...] = ()

    @classmethod
    def from_protocol(
        cls,
        protocol: ProtocolConstants,
        corpus_id: str,
        rung_sizes: tuple[int, ...],
        manifest_hash: str,
    ) -> CorpusBuildOptions:
        return cls(
            corpus_id=corpus_id,
            rung_sizes=rung_sizes,
            subsample_seed=protocol.require_integer("corpus.subsample_seed"),
            session_key_names=protocol.require_texts("chunking.session_window_key"),
            inactivity_split_minutes=protocol.require_integer(
                "chunking.session_inactivity_split_minutes"
            ),
            maximum_unit_events=protocol.require_integer("corpus.maximum_events_per_sampling_unit"),
            manifest_hash=manifest_hash,
        )


@dataclass(frozen=True, slots=True)
class VerificationReport:
    checked_rung_sizes: tuple[int, ...]
    violations: tuple[RuleViolation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations


def build_corpus_rungs(
    loader: CorpusLoader,
    data_root: Path,
    miner: TemplateMiner,
    store: EventStore,
    options: CorpusBuildOptions,
) -> tuple[CorpusSlice, ...]:
    """Loads, templates and subsamples one corpus, writing one immutable slice per rung.

    Templates are mined over the whole corpus before it is cut, so a template identifier means the
    same thing at every rung. Mining after the cut would let each rung learn its own templates and
    make the with-and-without-Drain ablation differ between scales for reasons unrelated to it.

    The corpus is read twice and never held whole. The first read trains the miner and keeps each
    event without its text, which is all the draw needs; the second assigns the settled templates
    and keeps only the drawn events. A real corpus runs to millions of events, and its text is
    most of their weight.
    """
    sampling_view = learn_templates(loader.load(data_root), miner)
    units = build_sampling_units(
        sampling_view,
        options.session_key_names,
        options.inactivity_split_minutes,
        maximum_unit_events=options.maximum_unit_events,
    )
    del sampling_view
    selections = subsample_preserving_anomaly_ratio(
        units,
        options.rung_sizes,
        options.subsample_seed,
        options.pinned_unit_ids,
        pinned_from_rung=pin_bedrock_units(units, options.bedrock),
    )
    drawn = {event_id for selection in selections for event_id in selection.event_ids}
    events_by_id = {
        event.event_id: event
        for event in assign_templates(loader.load(data_root), miner, keep=drawn)
    }
    rungs_to_write = [
        (
            CorpusSlice(
                corpus_id=options.corpus_id,
                rung_size=selection.rung_size,
                subsample_seed=options.subsample_seed,
                manifest_hash=options.manifest_hash,
                event_count=len(selection.event_ids),
            ),
            [events_by_id[event_id] for event_id in selection.event_ids],
        )
        for selection in selections
    ]
    # A written slice cannot be taken back, so refuse before writing any rung if one already
    # exists; otherwise a rebuild would leave the smaller rungs new and the larger one old.
    for corpus_slice, _ in rungs_to_write:
        _refuse_if_written(store, corpus_slice)
    for corpus_slice, events_of_rung in rungs_to_write:
        store.write(corpus_slice, events_of_rung)
    return tuple(corpus_slice for corpus_slice, _ in rungs_to_write)


def _refuse_if_written(store: EventStore, corpus_slice: CorpusSlice) -> None:
    try:
        store.event_count(corpus_slice)
    except CorpusNotAvailableError:
        return
    raise SliceAlreadyWrittenError(corpus_slice.slice_id)


def verify_corpus_rungs(
    loader: CorpusLoader,
    data_root: Path,
    store: EventStore,
    slices: Sequence[CorpusSlice],
    options: CorpusBuildOptions,
) -> VerificationReport:
    """Audits stored rungs against the source corpus, naming every rule that does not hold.

    Whole-unit integrity and the native ratio can only be judged against the corpus the rungs were
    cut from, so the source is loaded again rather than trusting the stored rungs to describe
    themselves.
    """
    # Only the draw is audited, so the source is kept without its text, as the build keeps it.
    source_events = tuple(
        replace(event, message="", raw_line="") for event in loader.load(data_root)
    )
    units = build_sampling_units(
        source_events,
        options.session_key_names,
        options.inactivity_split_minutes,
        maximum_unit_events=options.maximum_unit_events,
    )
    largest_attack_unit = max((len(unit.event_ids) for unit in units if unit.is_attack), default=0)
    attack_events = sum(len(unit.event_ids) for unit in units if unit.is_attack)

    slices_by_size = sorted(slices, key=lambda corpus_slice: corpus_slice.rung_size)
    events_by_rung_size = {
        corpus_slice.rung_size: tuple(store.read(corpus_slice)) for corpus_slice in slices_by_size
    }
    violations: list[RuleViolation] = []
    violations.extend(_nesting_violations(slices_by_size, events_by_rung_size))
    for corpus_slice in slices_by_size:
        event_ids_in_rung = {
            event.event_id for event in events_by_rung_size[corpus_slice.rung_size]
        }
        violations.extend(
            _partial_unit_violations(corpus_slice.rung_size, event_ids_in_rung, units)
        )
        violations.extend(
            _ratio_violations(
                corpus_slice.rung_size,
                events_by_rung_size[corpus_slice.rung_size],
                attack_events,
                len(source_events),
                largest_attack_unit,
            )
        )
    return VerificationReport(
        checked_rung_sizes=tuple(corpus_slice.rung_size for corpus_slice in slices_by_size),
        violations=tuple(violations),
    )


def _nesting_violations(
    slices_by_size: Sequence[CorpusSlice],
    events_by_rung_size: dict[int, tuple[NormalizedEvent, ...]],
) -> list[RuleViolation]:
    selections = [
        RungSelection(
            rung_size=corpus_slice.rung_size,
            unit_ids=(),
            event_ids=tuple(
                event.event_id for event in events_by_rung_size[corpus_slice.rung_size]
            ),
            attack_event_count=0,
        )
        for corpus_slice in slices_by_size
    ]
    try:
        check_rungs_are_nested(selections)
    except RungNestingViolationError as failure:
        return [RuleViolation(RULE_RUNGS_ARE_NESTED, str(failure))]
    return []


def _partial_unit_violations(
    rung_size: int, event_ids_in_rung: set[str], units: Sequence[SamplingUnit]
) -> list[RuleViolation]:
    violations: list[RuleViolation] = []
    for unit in units:
        events_of_unit_in_rung = sum(event_id in event_ids_in_rung for event_id in unit.event_ids)
        if 0 < events_of_unit_in_rung < len(unit.event_ids):
            violations.append(
                RuleViolation(
                    RULE_SUBSAMPLE_DRAWS_WHOLE_UNITS,
                    f"rung {rung_size} holds {events_of_unit_in_rung} of "
                    f"{len(unit.event_ids)} events of "
                    f"{unit.unit_id}",
                )
            )
    return violations


def _ratio_violations(
    rung_size: int,
    events: Sequence[NormalizedEvent],
    corpus_attack_events: int,
    corpus_events: int,
    largest_attack_unit: int,
) -> list[RuleViolation]:
    """A rung fills attack events by whole units, so it may fall short of its target by less than
    the largest attack unit, and it may never exceed it."""
    wanted_attack_events = (2 * corpus_attack_events * rung_size + corpus_events) // (
        2 * corpus_events
    )
    actual_attack_events = sum(event.is_attack_labelled for event in events)
    if 0 <= wanted_attack_events - actual_attack_events < max(largest_attack_unit, 1):
        return []
    return [
        RuleViolation(
            RULE_ANOMALY_RATIO_IS_NATIVE,
            f"rung {rung_size} holds {actual_attack_events} attack events; the native ratio calls "
            f"for {wanted_attack_events} (at most {largest_attack_unit - 1} short)",
        )
    ]
