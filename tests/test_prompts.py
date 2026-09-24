"""The prompt: its schema read off `Verdict`, its vocabulary off the corpus, its cap off tokens."""

from __future__ import annotations

from dataclasses import fields
from datetime import UTC, datetime

import pytest

from bakeoff.domain.prompts import (
    TRUNCATION_MARKER,
    AnswerVocabulary,
    EvidenceLine,
    build_prompt,
    cap_text_to_tokens,
    verdict_schema_block,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.verdicts import Verdict
from query_builders import make_query

VOCABULARY = AnswerVocabulary(
    run_noun="testbed", run_ids=("fox", "harrison"), step_labels=("dirb", "wpscan")
)
EVIDENCE = (
    EvidenceLine("fox/vpn/openvpn.log:12", datetime(2022, 1, 18, 11, 59, tzinfo=UTC), "login"),
    EvidenceLine("fox/web/access.log:40", datetime(2022, 1, 18, 12, 0, tzinfo=UTC), "GET /"),
)


def count_words(text: str) -> int:
    return len(text.split())


def test_the_schema_block_names_every_verdict_field_and_nothing_else() -> None:
    block = verdict_schema_block()

    named = [line.split('"')[1] for line in block.splitlines() if line.startswith('- "')]
    assert named == [field.name for field in fields(Verdict)]


def test_the_classification_choices_come_from_the_enumeration() -> None:
    assert '"classification": one of "benign", "malicious"' in verdict_schema_block()


def test_the_evidence_is_shown_in_the_order_given_with_its_ids_in_brackets() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert "[fox/vpn/openvpn.log:12] login\n[fox/web/access.log:40] GET /" in prompt.user_text
    assert "Question: question PL-1" in prompt.user_text


def test_an_id_is_cited_without_the_brackets_it_is_shown_in() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert "the text inside the square brackets" in prompt.system_text
    assert "written without the brackets" in prompt.system_text


def test_an_abstention_is_told_to_leave_both_the_answer_and_the_citations_empty() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert "leave answer_set and cited_event_ids empty" in prompt.system_text


def test_a_chain_is_answered_in_the_corpus_step_names() -> None:
    prompt = build_prompt(make_query("CH-1", QueryClass.CHAIN), EVIDENCE, VOCABULARY)

    assert "named only from this list (alphabetical): dirb, wpscan" in prompt.user_text


def test_the_step_and_run_names_are_listed_alphabetically_not_in_attack_order() -> None:
    """The loader's order is roughly the attack's, which is the order a chain is scored on."""
    in_attack_order = AnswerVocabulary(
        run_noun="testbed",
        run_ids=("santos", "fox", "harrison"),
        step_labels=("scan", "dirb", "wpscan", "cracking"),
    )

    chain = build_prompt(make_query("CH-1", QueryClass.CHAIN), EVIDENCE, in_attack_order)
    precedent = build_prompt(make_query("PR-1", QueryClass.PRECEDENT), EVIDENCE, in_attack_order)

    assert "cracking, dirb, scan, wpscan." in chain.user_text
    assert "fox, harrison, santos." in precedent.user_text


def test_a_precedent_is_answered_in_the_corpus_run_names() -> None:
    prompt = build_prompt(make_query("PR-1", QueryClass.PRECEDENT), EVIDENCE, VOCABULARY)

    assert "every other testbed" in prompt.user_text
    assert "fox, harrison" in prompt.user_text


def test_a_point_lookup_is_answered_in_values_from_the_events() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert "exactly as it appears in the events" in prompt.user_text
    assert "dirb" not in prompt.user_text


def test_no_evidence_is_said_rather_than_left_blank() -> None:
    assert "(no events)" in build_prompt(make_query("PL-1"), (), VOCABULARY).user_text


def test_the_full_text_is_the_system_part_then_the_user_part() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert prompt.full_text.startswith(prompt.system_text)
    assert prompt.full_text.endswith(prompt.user_text)


def test_an_event_within_the_cap_is_left_whole() -> None:
    assert cap_text_to_tokens("one two three", 3, count_words) == "one two three"


def test_an_event_over_the_cap_is_cut_on_words_and_says_so() -> None:
    # six words, cap four: three words plus the one-word marker is the longest that fits
    capped = cap_text_to_tokens("a b c d e f", 4, count_words)

    assert capped == "a b c" + TRUNCATION_MARKER
    assert count_words(capped) <= 4


@pytest.mark.parametrize("cap", [1, 2, 7])
def test_a_capped_event_never_exceeds_the_cap(cap: int) -> None:
    capped = cap_text_to_tokens("one two three four five six seven eight nine", cap, count_words)

    assert count_words(capped) <= max(cap, count_words(TRUNCATION_MARKER))


@pytest.mark.parametrize(
    "text", ["abcdefghijklmnopqrstuvwxyz", "abcdefghijklmnopqrstuvwxyz and more words"]
)
def test_a_first_word_longer_than_the_cap_is_cut_inside_rather_than_dropped(text: str) -> None:
    # counted in characters, cap twenty: the twelve-character marker leaves room for eight
    capped = cap_text_to_tokens(text, 20, len)

    assert capped == "abcdefgh" + TRUNCATION_MARKER
    assert len(capped) == 20


def test_a_cap_smaller_than_the_marker_leaves_the_marker_alone() -> None:
    assert cap_text_to_tokens("abcdefghijklmnopqrstuvwxyz", 5, len) == TRUNCATION_MARKER
