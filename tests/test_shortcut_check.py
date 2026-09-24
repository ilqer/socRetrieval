"""S3 and S4, C3's two checks on the ground truth (protocol 4.3, `shortcut_check.*`).

S3 asks whether one normalised field gives the attack label away on its own; S4 whether a query's
text holds a term that only attack lines hold. Both are checked on rungs small enough to work out
on paper. S3 fits on the earliest 80% of a rung and judges the latest 20%, so ten events are
judged on the last two.
"""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.lexical_tokenising import TokenisingOptions
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.rendering import RenderProfile
from bakeoff.domain.shortcut_check import (
    SingleFieldCheck,
    attack_only_terms,
    leaked_terms,
    probe_single_fields,
)
from event_builders import make_event


def rung_of(
    attack_positions: set[int], *, source_system_follows_label: bool
) -> tuple[NormalizedEvent, ...]:
    """Ten events a minute apart; the attacks where asked, every other field the same throughout
    except the identifier and the timestamp, which differ on every event."""
    return tuple(
        make_event(
            f"e{position}",
            f"09:0{position}:00",
            source_system=(
                "ids" if source_system_follows_label and position in attack_positions else "auth"
            ),
            run_id="r1" if position in attack_positions else None,
            step_label="T1" if position in attack_positions else None,
        )
        for position in range(10)
    )


# e1, e4 and e8 are attacks. e8 and e9 are judged, one attack and one benign line.
LEAKY_RUNG = rung_of({1, 4, 8}, source_system_follows_label=True)


def test_a_field_that_gives_the_label_away_on_later_events_scores_one() -> None:
    probe = probe_single_fields(LEAKY_RUNG, train_share=0.8)

    assert probe.judged_event_count == 2
    assert probe.accuracy_by_field_name["source_system"] == 1.0


def test_no_field_answers_the_commoner_fitted_label_for_every_judged_event() -> None:
    # Two attacks among the eight fitted events, so no field answers benign: right on e9 only.
    probe = probe_single_fields(LEAKY_RUNG, train_share=0.8)

    assert probe.no_field_accuracy == 0.5


def test_a_field_unique_to_each_event_scores_what_no_field_scores() -> None:
    """Judged on the events it was fitted on, the identifier would memorise every label: 1.0."""
    probe = probe_single_fields(LEAKY_RUNG, train_share=0.8)

    assert probe.accuracy_by_field_name["event_id"] == probe.no_field_accuracy
    assert probe.accuracy_by_field_name["timestamp_utc"] == probe.no_field_accuracy


def test_the_split_follows_the_clock_not_the_order_events_arrive_in() -> None:
    assert probe_single_fields(tuple(reversed(LEAKY_RUNG)), 0.8) == probe_single_fields(
        LEAKY_RUNG, 0.8
    )


def test_the_check_names_the_field_above_the_flag_and_above_no_field(
    protocol: ProtocolConstants,
) -> None:
    check = SingleFieldCheck.of(LEAKY_RUNG, protocol)

    assert check.contaminated_field_names == ("source_system",)


def test_the_class_balance_alone_contaminates_no_field(protocol: ProtocolConstants) -> None:
    # One attack, fitted; both judged events benign. Answering benign scores 1.0 having read
    # nothing, so every field clears the 0.7 flag and none of them knows more than no field.
    check = SingleFieldCheck.of(rung_of({2}, source_system_follows_label=True), protocol)

    assert check.probe.accuracy_by_field_name["source_system"] == 1.0
    assert check.contaminated_field_names == ()


def test_a_rung_holding_one_label_contaminates_no_field(protocol: ProtocolConstants) -> None:
    check = SingleFieldCheck.of(rung_of(set(), source_system_follows_label=False), protocol)

    assert check.contaminated_field_names == ()


def test_a_rung_too_small_to_judge_is_refused_rather_than_scored() -> None:
    with pytest.raises(InvalidConfigurationError, match="1 event"):
        probe_single_fields((make_event("e1"),), train_share=0.8)


# ---- S4 -----------------------------------------------------------------------------------------

BENIGN_LOGIN = make_event("b1", "09:00:00", message="Accepted password for alice from 10.0.0.5")
ATTACK_LOGIN = make_event(
    "a1",
    "09:01:00",
    user="svc_backup",
    message="Failed password for admin from 203.0.113.44",
    run_id="r1",
    step_label="T1110",
)


def attack_only(protocol: ProtocolConstants) -> frozenset[str]:
    return attack_only_terms(
        (BENIGN_LOGIN, ATTACK_LOGIN),
        RenderProfile.from_protocol(protocol),
        TokenisingOptions.from_protocol(protocol),
    )


def test_a_term_only_attack_lines_hold_is_attack_only(protocol: ProtocolConstants) -> None:
    terms = attack_only(protocol)

    assert {"203.0.113.44", "admin", "failed"} <= terms
    assert "password" not in terms
    assert "from" not in terms


def test_a_field_the_normaliser_pulled_out_counts_as_well_as_the_raw_line(
    protocol: ProtocolConstants,
) -> None:
    """The protocol renders the fields before the line, so the user name is indexed on its own."""
    assert "svc_backup" in attack_only(protocol)


def test_a_query_leaks_the_attack_only_terms_its_text_holds(protocol: ProtocolConstants) -> None:
    leaked = leaked_terms(
        "Which accounts failed to log in from 203.0.113.44",
        attack_only(protocol),
        TokenisingOptions.from_protocol(protocol),
    )

    assert leaked == ("203.0.113.44", "failed")


def test_a_query_is_cut_as_the_lexical_arms_cut_it(protocol: ProtocolConstants) -> None:
    """Case folded, and split on the protocol's characters, exactly as BM25 reads the query."""
    leaked = leaked_terms(
        "FAILED (203.0.113.44)",
        attack_only(protocol),
        TokenisingOptions.from_protocol(protocol),
    )

    assert leaked == ("203.0.113.44", "failed")


def test_a_query_holding_no_attack_only_term_leaks_nothing(protocol: ProtocolConstants) -> None:
    leaked = leaked_terms(
        "Did alice log in from 10.0.0.5",
        attack_only(protocol),
        TokenisingOptions.from_protocol(protocol),
    )

    assert leaked == ()
