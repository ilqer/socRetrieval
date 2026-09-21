"""S3, the single-field contamination probe (protocol `shortcut_check.single_field_accuracy_flag`).

If one normalised field predicts the attack label on its own, then any model given that field is
measuring the corpus's bookkeeping rather than detection, and the control it feeds is measuring
contamination. The probe is deliberately the dumbest classifier there is: predict whatever label
that field's value usually carries.
"""

from __future__ import annotations

from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.shortcut_check import contaminated_field_names, single_field_accuracy
from event_builders import make_event


def test_a_field_that_gives_the_label_away_scores_one() -> None:
    # source_system splits the two labels perfectly: every ids line is an attack, every auth line
    # is benign, so knowing the field is knowing the answer.
    events = (
        make_event("e1", "09:00:00", source_system="ids", run_id="r1", step_label="T1"),
        make_event("e2", "09:01:00", source_system="ids", run_id="r1", step_label="T1"),
        make_event("e3", "09:02:00", source_system="auth"),
        make_event("e4", "09:03:00", source_system="auth"),
    )

    assert single_field_accuracy(events, "source_system") == 1.0


def test_a_field_that_says_nothing_scores_the_majority_class() -> None:
    # One value for everything, so the best the probe can do is always answer "benign": 3 of 4.
    events = (
        make_event("e1", "09:00:00", source_system="auth", run_id="r1", step_label="T1"),
        make_event("e2", "09:01:00", source_system="auth"),
        make_event("e3", "09:02:00", source_system="auth"),
        make_event("e4", "09:03:00", source_system="auth"),
    )

    assert single_field_accuracy(events, "source_system") == 0.75


def test_the_probe_names_every_field_over_the_protocol_threshold(
    protocol: ProtocolConstants,
) -> None:
    # host_name gives the label away; severity is the same on every line and cannot.
    events = (
        make_event(
            "e1", "09:00:00", host="compromised", severity="info", run_id="r1", step_label="T1"
        ),
        make_event(
            "e2", "09:01:00", host="compromised", severity="info", run_id="r1", step_label="T1"
        ),
        make_event("e3", "09:02:00", host="intranet", severity="info"),
        make_event("e4", "09:03:00", host="intranet", severity="info"),
    )

    flagged = contaminated_field_names(events, protocol)

    assert "host_name" in flagged
    assert "severity" not in flagged


def test_a_rung_with_only_one_label_cannot_be_probed(protocol: ProtocolConstants) -> None:
    """Everything benign means every field predicts perfectly and none of it means anything."""
    events = (
        make_event("e1", "09:00:00", host="intranet"),
        make_event("e2", "09:01:00", host="other"),
    )

    assert contaminated_field_names(events, protocol) == ()
