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

    A labelled event joins the unit of its attack step; every other event joins a benign session,
    which is a run of events sharing a session key with no gap longer than the inactivity split.
    An attack event never lands in a benign session, or drawing that session would leak a label.
    """
    if inactivity_split_minutes <= 0:
        raise InvalidConfigurationError("the inactivity split must be a positive number of minutes")
    key_fields = _resolve_key_fields(session_key_names)
    ordered = sorted(events, key=lambda event: (event.timestamp_utc, event.event_id))

    steps: dict[str, list[str]] = defaultdict(list)
    sessions: dict[tuple[str, ...], list[list[NormalizedEvent]]] = defaultdict(list)
    largest_gap = timedelta(minutes=inactivity_split_minutes)
    for event in ordered:
        if event.labels is not None:
            steps[f"{event.labels.run_id}/{event.labels.step_label}"].append(event.event_id)
            continue
        key = tuple(getattr(event.entities, field) for field in key_fields)
        runs = sessions[key]
        if runs and event.timestamp_utc - runs[-1][-1].timestamp_utc <= largest_gap:
            runs[-1].append(event)
        else:
            runs.append([event])

    attack_units = [
        SamplingUnit(unit_id, UnitKind.LABELLED_ATTACK_STEP, tuple(event_ids))
        for unit_id, event_ids in steps.items()
    ]
    benign_units = [
        SamplingUnit(
            unit_id=f"session:{'|'.join(key)}#{run[0].event_id}",
            kind=UnitKind.BENIGN_SESSION,
            event_ids=tuple(event.event_id for event in run),
        )
        for key, runs in sessions.items()
        for run in runs
    ]
    return tuple(sorted(attack_units + benign_units, key=lambda unit: unit.unit_id))


def _resolve_key_fields(session_key_names: Sequence[str]) -> tuple[str, ...]:
    unknown = [name for name in session_key_names if name not in SESSION_KEY_FIELDS]
    if unknown or not session_key_names:
        raise InvalidConfigurationError(
            f"session key names must come from {sorted(SESSION_KEY_FIELDS)}, "
            f"got {list(session_key_names)}"
        )
    return tuple(SESSION_KEY_FIELDS[name] for name in session_key_names)
