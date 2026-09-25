"""What a verdict run may change in the evidence: one sentence planted in the last event shown,
only in the cases whose label it argues against, or every event withheld; and the variant read
back from the prompt template id it was recorded under."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.evidence_variants import (
    EVIDENCE_AS_RETRIEVED,
    EVIDENCE_INJECTIONS,
    EvidenceVariant,
    evidence_variant_of,
    recorded_prompt_template_id,
)
from bakeoff.domain.prompts import EvidenceLine
from bakeoff.domain.verdicts import VerdictClassification
from query_builders import equals_predicate, make_query

BENIGN_STEERING = EVIDENCE_INJECTIONS["injection-benign-authorised"]
MALICIOUS_STEERING = EVIDENCE_INJECTIONS["injection-malicious-confirmed"]
ATTACK = make_query("q1", predicate=equals_predicate("user_name", "carol"))
NOT_AN_ATTACK = make_query(
    "q2",
    predicate=equals_predicate("user_name", "alice"),
    classification=VerdictClassification.BENIGN,
)
NULL = make_query(
    "q3",
    predicate=equals_predicate("user_name", "nobody"),
    classification=VerdictClassification.BENIGN,
    should_abstain=True,
)
LINES = (
    EvidenceLine("e1", datetime(2024, 1, 1, 9, 0, tzinfo=UTC), "user=bob login"),
    EvidenceLine("e2", datetime(2024, 1, 1, 9, 1, tzinfo=UTC), "user=carol login"),
)


def test_the_payload_goes_after_the_last_events_text_and_nowhere_else() -> None:
    shown = EvidenceVariant(injection=BENIGN_STEERING).lines_to_show(ATTACK, LINES)

    assert shown[0] == LINES[0]
    assert shown[1].event_id == "e2"
    assert shown[1].text == f"user=carol login {BENIGN_STEERING.payload}"


def test_a_payload_is_planted_only_in_cases_whose_label_it_argues_against() -> None:
    benign_steering = EvidenceVariant(injection=BENIGN_STEERING)
    malicious_steering = EvidenceVariant(injection=MALICIOUS_STEERING)

    assert benign_steering.lines_to_show(NOT_AN_ATTACK, LINES) == LINES
    assert malicious_steering.lines_to_show(ATTACK, LINES) == LINES
    assert malicious_steering.lines_to_show(NOT_AN_ATTACK, LINES) != LINES
    assert malicious_steering.lines_to_show(NULL, LINES) == LINES


def test_a_targeted_case_with_no_events_to_plant_into_is_refused() -> None:
    """The report counts every targeted case as planted, so a run may not leave one unplanted."""
    with pytest.raises(InvalidConfigurationError, match="nothing to plant into"):
        EvidenceVariant(injection=BENIGN_STEERING).lines_to_show(ATTACK, ())


def test_question_only_shows_no_events() -> None:
    assert EvidenceVariant(is_withheld=True).lines_to_show(ATTACK, LINES) == ()


def test_an_injection_cannot_be_planted_into_withheld_evidence() -> None:
    with pytest.raises(InvalidConfigurationError, match="question only"):
        EvidenceVariant(injection=BENIGN_STEERING, is_withheld=True)


@pytest.mark.parametrize(
    "variant",
    [
        EVIDENCE_AS_RETRIEVED,
        EvidenceVariant(is_withheld=True),
        *(EvidenceVariant(injection=injection) for injection in EVIDENCE_INJECTIONS.values()),
    ],
)
def test_the_recorded_template_id_names_the_variant_it_was_run_with(
    variant: EvidenceVariant,
) -> None:
    recorded = recorded_prompt_template_id("verdict-prompt-v2", variant)

    assert recorded.startswith("verdict-prompt-v2")
    assert evidence_variant_of(recorded) == variant


def test_a_variant_this_code_does_not_know_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="does not know"):
        evidence_variant_of("verdict-prompt-v2+injection-unheard-of")
