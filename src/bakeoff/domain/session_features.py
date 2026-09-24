"""What C1 learns from: session windows as message-count vectors (`controls.c1_classical`).

Message-count vectors rank first among the classical feature sets, and the window is the unit
because a single log line carries almost no signal while a session of them carries the shape of
what happened. Both readings are the protocol's, not this module's choice.

Nothing here reads a label to decide a window's boundaries. Windowing on labels would hand the
classifier the answer in the shape of the data, which is the same contamination the shortcut
check exists to catch.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.sampling_units import group_into_session_windows


def message_type_of(event: NormalizedEvent) -> str:
    """One column of the count vector.

    The mined template when there is one, so `sudo: alice` and `sudo: bob` count as one kind of
    thing rather than two; the raw message otherwise, which is what `NoOpTemplateMiner` leaves.
    """
    return event.template_id or event.message


@dataclass(frozen=True, slots=True)
class SessionWindow:
    window_id: str
    event_ids: tuple[str, ...]
    opened_at: datetime
    is_attack: bool
    counts: Mapping[str, int]

    @classmethod
    def of(cls, events: Sequence[NormalizedEvent]) -> SessionWindow:
        if not events:
            raise InvalidConfigurationError("a session window holds at least one event")
        counts: dict[str, int] = {}
        for event in events:
            kind = message_type_of(event)
            counts[kind] = counts.get(kind, 0) + 1
        return cls(
            window_id=events[0].event_id,
            event_ids=tuple(event.event_id for event in events),
            opened_at=events[0].timestamp_utc,
            # A window is an attack window if anything in it is: a session holding one attack
            # step is not a benign session with a footnote.
            is_attack=any(event.is_attack_labelled for event in events),
            counts=counts,
        )


@dataclass(frozen=True, slots=True)
class WindowedRung:
    """Every session window of one rung, with the vocabulary their vectors are written in."""

    windows: tuple[SessionWindow, ...]
    vocabulary: tuple[str, ...]

    @classmethod
    def of(
        cls,
        events: Iterable[NormalizedEvent],
        session_key_names: Sequence[str],
        inactivity_split_minutes: int,
    ) -> WindowedRung:
        grouped = group_into_session_windows(events, session_key_names, inactivity_split_minutes)
        windows = tuple(SessionWindow.of(window) for window in grouped)
        # Sorted, so the column a message type occupies does not depend on which window happened
        # to mention it first. A vector means nothing unless both fits read the same columns.
        vocabulary = tuple(sorted({kind for window in windows for kind in window.counts}))
        return cls(windows=windows, vocabulary=vocabulary)

    def vectors_of(self, windows: Sequence[SessionWindow]) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(float(window.counts.get(kind, 0)) for kind in self.vocabulary)
            for window in windows
        )

    def labels_of(self, windows: Sequence[SessionWindow]) -> tuple[bool, ...]:
        return tuple(window.is_attack for window in windows)

    def chronological_split(
        self, train_share: float
    ) -> tuple[tuple[SessionWindow, ...], tuple[SessionWindow, ...]]:
        """The earlier windows to fit on, the later ones to be judged on (protocol §3 r40).

        Chronological rather than random: a random split puts a session's neighbours on both
        sides of the line, and the classifier then scores on what it has effectively already
        seen. Every published evaluation that split log data randomly reported numbers that did
        not survive a time-ordered split.
        """
        if not 0.0 < train_share < 1.0:
            raise InvalidConfigurationError(
                f"a training share of {train_share} leaves one side of the split empty"
            )
        cut = int(len(self.windows) * train_share)
        if cut == 0 or cut == len(self.windows):
            # The share is legal and the split still empties a side, which a rung of one or two
            # windows does at 80/20. A classifier fitted on nothing answers every query the same
            # and would report that answer as a measurement.
            raise InvalidConfigurationError(
                f"{len(self.windows)} window(s) do not divide {train_share:.0%} / "
                f"{1 - train_share:.0%} with anything on both sides"
            )
        in_time_order = sorted(self.windows, key=_time_order_key)
        return tuple(in_time_order[:cut]), tuple(in_time_order[cut:])

    def windows_to_fit_for(
        self,
        judged: SessionWindow,
        train_share: float,
        held_out_window_ids: Collection[str],
    ) -> tuple[SessionWindow, ...]:
        """What a classifier that judges one window may be fitted on, in time order.

        The chronological split's earlier side, cut back to the windows that opened before the
        judged one, less every window held out. The split alone judges only its later side: a
        case anchored on the earlier side would be judged by a classifier fitted on the case
        itself and on the neighbours after it, which is the leak a time-ordered split exists to
        prevent. Moving the line back to the judged window keeps out both, and nothing on the
        later side is ever fitted on, so the protocol's share still bounds what is.
        """
        earlier_side, _later_side = self.chronological_split(train_share)
        judged_at = _time_order_key(judged)
        return tuple(
            window
            for window in earlier_side
            if _time_order_key(window) < judged_at and window.window_id not in held_out_window_ids
        )

    def window_holding(self, event_id: str) -> SessionWindow | None:
        """The window an anchor falls in, or None when the rung does not hold that event."""
        for window in self.windows:
            if event_id in window.event_ids:
                return window
        return None


def _time_order_key(window: SessionWindow) -> tuple[datetime, str]:
    """Where a window opened, with its identifier to order two that opened in the same instant."""
    return (window.opened_at, window.window_id)
