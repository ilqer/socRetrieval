from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import timedelta
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.subsampling import SamplingUnit, UnitKind

SESSION_KEY_FIELDS: Final[dict[str, str]] = {
    "host": "host_name",
    "process": "process_name",
    "user": "user_name",
}
"""The protocol names a session key with short words; this maps each onto an entity field."""


def build_sampling_units(
    events: Iterable[NormalizedEvent],
    session_key_names: Sequence[str],
    inactivity_split_minutes: int,
) -> tuple[SamplingUnit, ...]:
    """Groups events into the indivisible units a rung is drawn from.

    A labelled event joins the unit of its attack step; every other event joins a benign session
    window. An attack event never lands in a benign session, or drawing that session would leak a
    label. That label-awareness is why the chunker cannot reuse this function and shares only
    `group_into_session_windows` with it.
    """
    key_fields = _resolve_key_fields(session_key_names)
    events_in_time_order = sorted(events, key=lambda event: (event.timestamp_utc, event.event_id))

    attack_steps: dict[str, list[str]] = defaultdict(list)
    benign_events: list[NormalizedEvent] = []
    for event in events_in_time_order:
        if event.labels is not None:
            attack_steps[f"{event.labels.run_id}/{event.labels.step_label}"].append(event.event_id)
        else:
            benign_events.append(event)

    attack_units = [
        SamplingUnit(unit_id, UnitKind.LABELLED_ATTACK_STEP, tuple(event_ids))
        for unit_id, event_ids in attack_steps.items()
    ]
    benign_units = [
        SamplingUnit(
            unit_id=f"session:{'|'.join(_session_key_of(window[0], key_fields))}"
            f"#{window[0].event_id}",
            kind=UnitKind.BENIGN_SESSION,
            event_ids=tuple(event.event_id for event in window),
        )
        for window in group_into_session_windows(
            benign_events, session_key_names, inactivity_split_minutes
        )
    ]
    return tuple(sorted(attack_units + benign_units, key=lambda unit: unit.unit_id))


def group_into_session_windows(
    events: Iterable[NormalizedEvent],
    session_key_names: Sequence[str],
    inactivity_split_minutes: int,
) -> tuple[tuple[NormalizedEvent, ...], ...]:
    """Runs of events sharing a session key with no gap longer than the inactivity split.

    Shared by the subsampler and the chunker so that "what is a session" has one definition. It
    reads no label: the subsampler filters attack events out before calling it, and the chunker
    deliberately does not, because chunking on labels would hand a retriever the answer.
    """
    if inactivity_split_minutes <= 0:
        raise InvalidConfigurationError("the inactivity split must be a positive number of minutes")
    key_fields = _resolve_key_fields(session_key_names)
    longest_quiet_gap = timedelta(minutes=inactivity_split_minutes)

    windows_by_session_key: dict[tuple[str, ...], list[list[NormalizedEvent]]] = defaultdict(list)
    for event in sorted(events, key=lambda event: (event.timestamp_utc, event.event_id)):
        windows = windows_by_session_key[_session_key_of(event, key_fields)]
        if windows and event.timestamp_utc - windows[-1][-1].timestamp_utc <= longest_quiet_gap:
            windows[-1].append(event)
        else:
            windows.append([event])

    # Ordered by where each window opens, so a chunk identifier does not depend on the order the
    # session keys happened to be inserted.
    return tuple(
        tuple(window)
        for window in sorted(
            (window for windows in windows_by_session_key.values() for window in windows),
            key=lambda window: (window[0].timestamp_utc, window[0].event_id),
        )
    )


def _session_key_of(event: NormalizedEvent, key_fields: Sequence[str]) -> tuple[str, ...]:
    return tuple(getattr(event.entities, field) for field in key_fields)


def _resolve_key_fields(session_key_names: Sequence[str]) -> tuple[str, ...]:
    unknown = [name for name in session_key_names if name not in SESSION_KEY_FIELDS]
    if unknown or not session_key_names:
        raise InvalidConfigurationError(
            f"session key names must come from {sorted(SESSION_KEY_FIELDS)}, "
            f"got {list(session_key_names)}"
        )
    return tuple(SESSION_KEY_FIELDS[name] for name in session_key_names)
