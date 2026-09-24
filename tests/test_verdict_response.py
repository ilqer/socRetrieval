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


@pytest.mark.parametrize(
    ("cited", "answered"),
    [
        ("[fox/vpn/openvpn.log:12]", "[192.168.130.77]"),
        (' "[fox/vpn/openvpn.log:12]" ', '"192.168.130.77"'),
        ("'fox/vpn/openvpn.log:12'", " 192.168.130.77 "),
        ("`[ fox/vpn/openvpn.log:12 ]`", "'[192.168.130.77]'"),
    ],
)
def test_an_id_or_value_copied_with_its_brackets_or_quotes_is_read_without_them(
    cited: str, answered: str
) -> None:
    verdict = read_verdict(
        VerdictResponse(
            "PL-1", json.dumps(REPLY | {"cited_event_ids": [cited], "answer_set": [answered]})
        )
    )

    assert verdict.cited_event_ids == ("fox/vpn/openvpn.log:12",)
    assert verdict.answer_set == ("192.168.130.77",)


@pytest.mark.parametrize(
    ("listed", "read_as"),
    [("[[fox/vpn/openvpn.log:12]]", "[fox/vpn/openvpn.log:12]"), ("[::1]:8080", "[::1]:8080")],
)
def test_only_one_outer_pair_of_brackets_is_removed(listed: str, read_as: str) -> None:
    verdict = read_verdict(VerdictResponse("PL-1", json.dumps(REPLY | {"answer_set": [listed]})))

    assert verdict.answer_set == (read_as,)


def test_a_reply_cut_off_inside_its_reasoning_is_refused_despite_a_draft_there() -> None:
    text = f"<think>a first draft: {json.dumps(REPLY)} but the address may be wrong, so"

    with pytest.raises(VerdictSchemaViolationError, match="never closes"):
        read(text)


def test_a_reasoning_block_opened_again_after_a_closed_one_is_refused() -> None:
    text = f"<think>first</think>{json.dumps(REPLY)}<think>on second thought"

    with pytest.raises(VerdictSchemaViolationError, match="PL-1: the reply opens a reasoning"):
        read(text)


@pytest.mark.parametrize(
    "answer",
    [
        {"answer_set": ["192.168.130.77"], "cited_event_ids": []},
        {"answer_set": [], "cited_event_ids": ["fox/vpn/openvpn.log:12"]},
    ],
)
def test_an_abstention_that_still_answers_is_refused(answer: dict[str, object]) -> None:
    with pytest.raises(VerdictSchemaViolationError, match="PL-1: the reply abstains yet answers"):
        read(json.dumps(REPLY | answer | {"has_abstained": True}))


def test_an_abstention_with_no_answer_is_read() -> None:
    reply = REPLY | {"answer_set": [], "cited_event_ids": [], "has_abstained": True}

    assert read_verdict(VerdictResponse("PL-1", json.dumps(reply))).has_abstained is True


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
