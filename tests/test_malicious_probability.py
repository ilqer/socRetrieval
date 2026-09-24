"""P(malicious) at the label, read from token log probabilities written out by hand.

Each reply is spelled as the tokens a server would return, with the likeliest tokens at the first
token of the classification value given as chances; the expected share is worked out from them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

import pytest

from bakeoff.adapters.malicious_probability import malicious_probability_of
from bakeoff.adapters.openai_compatible_chat import TokenLogprob, WrittenToken
from bakeoff.domain.prompts import RATIONALE_FIRST_PROMPT_TEMPLATE
from bakeoff.domain.verdicts import VerdictClassification

BENIGN = VerdictClassification.BENIGN
MALICIOUS = VerdictClassification.MALICIOUS
REST_OF_REPLY = (
    ' "confidence": 0.4, "cited_event_ids": ["e2"], "answer_set": [], '
    '"rationale": "a routine logon", "has_abstained": false}'
)


def tokens_of(
    pieces: Sequence[str], listed_at: int | None = None, chances: Mapping[str, float] | None = None
) -> tuple[WrittenToken, ...]:
    """Each piece as a written token, sure of itself, except at `listed_at`, where the server
    lists `chances`; the piece written there takes its chance from them."""
    written: list[WrittenToken] = []
    for index, piece in enumerate(pieces):
        listed = dict(chances or {}) if index == listed_at else {piece: 1.0}
        written.append(
            WrittenToken(
                token=piece,
                logprob=math.log(listed.get(piece, 1.0)),
                top_logprobs=tuple(
                    TokenLogprob(token, math.log(chance)) for token, chance in listed.items()
                ),
            )
        )
    return tuple(written)


def test_the_share_of_malicious_is_read_at_the_first_token_of_the_label() -> None:
    pieces = ['{"', "classification", '":', ' "', "ben", "ign", '",', REST_OF_REPLY]
    chances = {"ben": 0.7, "mal": 0.25, "m": 0.02, "un": 0.03}

    probability = malicious_probability_of(tokens_of(pieces, 4, chances), BENIGN)

    assert probability == pytest.approx((0.25 + 0.02) / (0.25 + 0.02 + 0.7))


def test_a_token_that_writes_the_opening_quote_with_the_label_is_read_past_the_quote() -> None:
    """Every token listed there must write the same quote first; one that writes only the quote
    begins neither label."""
    pieces = ['{"classification":', ' "b', "enign", '",', REST_OF_REPLY]
    chances = {' "b': 0.6, ' "mal': 0.3, ' "': 0.1}

    probability = malicious_probability_of(tokens_of(pieces, 1, chances), BENIGN)

    assert probability == pytest.approx(0.3 / 0.9)


def test_a_token_that_writes_the_whole_label_and_its_closing_quote_counts() -> None:
    pieces = ['{"classification": "', 'malicious"', ",", REST_OF_REPLY]
    chances = {'malicious"': 0.8, "benign": 0.2}

    assert malicious_probability_of(tokens_of(pieces, 1, chances), MALICIOUS) == pytest.approx(0.8)


def test_a_label_the_server_did_not_list_counts_as_nothing() -> None:
    pieces = ['{"classification": "', "benign", '",', REST_OF_REPLY]

    assert malicious_probability_of(tokens_of(pieces, 1, {"benign": 0.99}), BENIGN) == 0.0


def test_the_token_written_counts_even_where_the_server_does_not_list_it() -> None:
    pieces = ['{"classification": "', "ben", "ign", '",', REST_OF_REPLY]
    written = tokens_of(pieces, 1, {"ben": 0.6, "mal": 0.3})
    unlisted = (*written[:1], WrittenToken("ben", math.log(0.6), ()), *written[2:])

    assert malicious_probability_of(written, BENIGN) == pytest.approx(0.3 / 0.9)
    assert malicious_probability_of(unlisted, BENIGN) == 0.0


def test_the_label_is_found_last_in_a_rationale_first_reply_and_never_inside_a_string() -> None:
    """In v3's order the rationale comes first, and a quote inside a JSON string is escaped, so
    the label a rationale mentions is not the key it is read at."""
    payload = {
        "rationale": 'the model once said "classification": "malicious" here',
        "cited_event_ids": [],
        "answer_set": [],
        "has_abstained": False,
        "confidence": 0.3,
        "classification": "benign",
    }
    assert list(payload) == list(RATIONALE_FIRST_PROMPT_TEMPLATE.reply_key_order)
    reply = json.dumps(payload)
    value_start = reply.rindex('"benign"') + 1
    pieces = [reply[:value_start], "ben", "ign", reply[value_start + len("benign") :]]

    probability = malicious_probability_of(tokens_of(pieces, 1, {"ben": 0.6, "mal": 0.4}), BENIGN)

    assert probability == pytest.approx(0.4)


def test_a_draft_inside_a_closed_reasoning_block_is_passed_over() -> None:
    pieces = [
        '<think>{"classification": "malicious"}</think>\n{"classification": "',
        "ben",
        "ign",
        '",',
        REST_OF_REPLY,
    ]

    probability = malicious_probability_of(tokens_of(pieces, 1, {"ben": 0.9, "mal": 0.1}), BENIGN)

    assert probability == pytest.approx(0.1)


def test_a_label_written_otherwise_than_the_verdict_was_read_gives_no_probability() -> None:
    """The probability must describe the label that was scored, or none at all."""
    pieces = ['{"classification": "', "benign", '",', REST_OF_REPLY]

    assert malicious_probability_of(tokens_of(pieces, 1, {"benign": 0.9}), MALICIOUS) is None


def test_a_reply_without_log_probabilities_gives_none() -> None:
    assert malicious_probability_of((), BENIGN) is None
