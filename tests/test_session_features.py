"""C1's features, before any classifier sees them (protocol `controls.c1_classical`)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.session_features import (
    C1_SETTINGS_PATH,
    WindowedRung,
    chronological_train_share,
    message_type_of,
)
from event_builders import make_event

KEY = ("host", "user")
SPLIT_MINUTES = 30


def rung_of(*events: object) -> WindowedRung:
    return WindowedRung.of(list(events), KEY, SPLIT_MINUTES)  # type: ignore[arg-type]


def test_a_window_counts_each_kind_of_message_it_holds() -> None:
    rung = rung_of(
        make_event("e1", "09:00:00", host="h", user="alice", message="failed password"),
        make_event("e2", "09:01:00", host="h", user="alice", message="failed password"),
        make_event("e3", "09:02:00", host="h", user="alice", message="accepted password"),
    )

    assert len(rung.windows) == 1
    assert rung.windows[0].counts == {"failed password": 2, "accepted password": 1}


def test_a_mined_template_is_what_gets_counted_rather_than_the_raw_line() -> None:
    """`sudo: alice` and `sudo: bob` are one kind of thing, which is the point of mining."""
    assert message_type_of(make_event("e1", message="sudo: alice")) == "sudo: alice"
    assert message_type_of(make_event("e2", message="sudo: alice", template_id="T7")) == "T7"


def test_the_vocabulary_is_ordered_so_a_column_means_one_thing() -> None:
    rung = rung_of(
        make_event("e1", "09:00:00", host="h", user="alice", message="zeta"),
        make_event("e2", "10:00:00", host="h", user="bob", message="alpha"),
    )

    assert rung.vocabulary == ("alpha", "zeta")


def test_a_window_vector_is_written_in_the_vocabulary_s_columns() -> None:
    rung = rung_of(
        make_event("e1", "09:00:00", host="h", user="alice", message="zeta"),
        make_event("e2", "10:00:00", host="h", user="bob", message="alpha"),
    )

    assert rung.vectors_of(rung.windows) == ((0.0, 1.0), (1.0, 0.0))


def test_a_window_holding_one_attack_step_is_an_attack_window() -> None:
    rung = rung_of(
        make_event("e1", "09:00:00", host="h", user="alice", message="a"),
        make_event(
            "e2", "09:01:00", host="h", user="alice", message="b", run_id="r1", step_label="T1110"
        ),
    )

    assert rung.labels_of(rung.windows) == (True,)


def test_the_split_puts_the_earlier_windows_on_the_training_side() -> None:
    rung = rung_of(
        *[
            make_event(f"e{n}", f"{8 + n:02d}:00:00", host="h", user=f"u{n}", message="m")
            for n in range(1, 6)
        ]
    )

    fitted_on, judged_on = rung.chronological_split(0.8)

    assert [window.window_id for window in fitted_on] == ["e1", "e2", "e3", "e4"]
    assert [window.window_id for window in judged_on] == ["e5"]


def test_a_split_that_empties_one_side_is_refused() -> None:
    rung = rung_of(make_event("e1", "09:00:00", host="h", user="alice", message="m"))

    with pytest.raises(InvalidConfigurationError, match="empty"):
        rung.chronological_split(1.0)


def test_the_window_an_anchor_falls_in_is_findable() -> None:
    rung = rung_of(
        make_event("e1", "09:00:00", host="h", user="alice", message="m"),
        make_event("e2", "09:01:00", host="h", user="alice", message="m"),
        make_event("e3", "11:00:00", host="h", user="bob", message="m"),
    )

    found = rung.window_holding("e2")

    assert found is not None
    assert found.window_id == "e1"
    assert rung.window_holding("absent") is None


def test_a_split_that_leaves_nothing_to_fit_on_is_refused() -> None:
    """The share is legal and the split still empties a side: one window, 80/20, cut at zero."""
    rung = rung_of(make_event("e1", "09:00:00", host="h", user="alice", message="m"))

    with pytest.raises(InvalidConfigurationError, match="1 window"):
        rung.chronological_split(0.8)


def five_sessions() -> WindowedRung:
    """One window per user, an hour apart: e1 to e4 on the earlier side at 80/20, e5 later."""
    return rung_of(
        *[
            make_event(f"e{n}", f"{8 + n:02d}:00:00", host="h", user=f"u{n}", message="m")
            for n in range(1, 6)
        ]
    )


def window_ids_to_fit_for(
    rung: WindowedRung, judged_id: str, held_out: frozenset[str] = frozenset()
) -> list[str]:
    judged = rung.window_holding(judged_id)
    assert judged is not None
    return [window.window_id for window in rung.windows_to_fit_for(judged, 0.8, held_out)]


def test_a_window_is_never_fitted_on_to_judge_itself_or_what_opened_after_it() -> None:
    """A case anchored on the earlier side is judged by what came before it, never by the
    neighbours after it that the chronological split exists to keep apart."""
    assert window_ids_to_fit_for(five_sessions(), "e3") == ["e1", "e2"]


def test_a_window_on_the_later_side_is_judged_by_the_whole_earlier_side() -> None:
    assert window_ids_to_fit_for(five_sessions(), "e5") == ["e1", "e2", "e3", "e4"]


def test_nothing_on_the_later_side_is_fitted_on_however_late_the_judged_window() -> None:
    rung = rung_of(
        *[
            make_event(f"e{n}", f"{8 + n:02d}:00:00", host="h", user=f"u{n}", message="m")
            for n in range(1, 11)
        ]
    )

    assert window_ids_to_fit_for(rung, "e10") == [f"e{n}" for n in range(1, 9)]


def test_a_held_out_window_is_never_fitted_on() -> None:
    assert window_ids_to_fit_for(five_sessions(), "e5", frozenset({"e2", "e4"})) == ["e1", "e3"]


def test_the_first_window_has_nothing_to_be_fitted_on() -> None:
    assert window_ids_to_fit_for(five_sessions(), "e1") == []


def test_the_training_share_is_read_off_the_protocols_spelling_of_the_split(
    protocol: ProtocolConstants,
) -> None:
    """C1 fits on it and S3 judges fields on it, so it is written once, in the protocol."""
    assert chronological_train_share(protocol) == 0.8


def test_a_split_that_is_not_chronological_is_refused(protocol: ProtocolConstants) -> None:
    entry = protocol.require_entry(C1_SETTINGS_PATH)
    settings = dict(protocol.require_mapping(C1_SETTINGS_PATH)) | {"split": "random_80_20"}
    shuffled = replace(
        protocol,
        entries=dict(protocol.entries) | {C1_SETTINGS_PATH: replace(entry, value=settings)},
    )

    with pytest.raises(InvalidConfigurationError, match="chronological_<train>_<test>"):
        chronological_train_share(shuffled)
