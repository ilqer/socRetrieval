"""A model's reply read against the schema the prompt showed it, refused loudly when it is not."""

from __future__ import annotations

import json

import pytest

from bakeoff.adapters.verdict_response import VerdictResponse, read_verdict
from bakeoff.domain.errors import VerdictSchemaViolationError
from bakeoff.domain.verdicts import VerdictClassification

REPLY = {
    "classification": "malicious",
    "confidence": 0.9,
    "cited_event_ids": ["fox/vpn/openvpn.log:12"],
    "answer_set": ["192.168.130.77"],
    "rationale": "The VPN login came from this address.",
    "has_abstained": False,
}


def read(text: str) -> object:
    return read_verdict(VerdictResponse(query_id="PL-1", raw_text=text))


def test_a_reply_matching_the_schema_becomes_a_verdict() -> None:
    verdict = read_verdict(VerdictResponse("PL-1", json.dumps(REPLY)))

    assert verdict.classification is VerdictClassification.MALICIOUS
    assert verdict.cited_event_ids == ("fox/vpn/openvpn.log:12",)
    assert verdict.answer_set == ("192.168.130.77",)
    assert verdict.confidence == pytest.approx(0.9)


def test_a_reasoning_block_and_a_code_fence_are_removed_before_reading() -> None:
    text = f"<think>the login is at 11:59</think>\n```json\n{json.dumps(REPLY)}\n```"

    assert read_verdict(VerdictResponse("PL-1", text)).has_abstained is False


def test_an_integer_confidence_is_a_number() -> None:
    verdict = read_verdict(VerdictResponse("PL-1", json.dumps(REPLY | {"confidence": 1})))

    assert verdict.confidence == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        ({"classification": "suspicious"}, "not one of"),
        ({"confidence": 1.5}, "outside"),
        ({"confidence": True}, "confidence"),
        ({"answer_set": "192.168.130.77"}, "answer_set"),
        ({"has_abstained": "no"}, "has_abstained"),
        ({"verdict": "malicious"}, "unexpected"),
    ],
)
def test_a_reply_off_the_schema_is_refused_by_name(
    change: dict[str, object], complaint: str
) -> None:
    with pytest.raises(VerdictSchemaViolationError, match=complaint):
        read(json.dumps(REPLY | change))


def test_a_missing_key_is_named() -> None:
    reply = {key: value for key, value in REPLY.items() if key != "rationale"}

    with pytest.raises(VerdictSchemaViolationError, match="rationale"):
        read(json.dumps(reply))


@pytest.mark.parametrize("text", ["I cannot tell.", "{not json}", "[1, 2]"])
def test_a_reply_with_no_json_object_is_refused(text: str) -> None:
    with pytest.raises(VerdictSchemaViolationError, match="PL-1"):
        read(text)
