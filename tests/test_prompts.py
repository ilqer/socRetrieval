"""The prompt: its schema read off `Verdict`, its vocabulary off the corpus, its cap off tokens."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from datetime import UTC, datetime

import pytest

from bakeoff.adapters.verdict_response import VerdictResponse, read_verdict
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.prompts import (
    DEFAULT_PROMPT_TEMPLATE,
    PROMPT_TEMPLATE_ID,
    PROMPT_TEMPLATES,
    RATIONALE_FIRST_PROMPT_TEMPLATE,
    TRIAGE_PROMPT_TEMPLATE,
    TRUNCATION_MARKER,
    AnswerVocabulary,
    EvidenceLine,
    build_prompt,
    cap_text_to_tokens,
    digest_of_prompt,
    event_notes_prompt,
    prompt_with_event_notes,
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


VERDICT_PROMPT_V2_POINT_LOOKUP = """\
You assist a SOC analyst. You are given a question about security logs and the log events \
retrieved for it. Answer from these events alone.
- Cite each event your answer rests on by its id: the text inside the square brackets at the \
start of its line, written without the brackets. Cite nothing you were not shown.
- If the events do not answer the question, set has_abstained to true, leave answer_set and \
cited_event_ids empty and say why in rationale.

Reply with one JSON object and nothing else. Every key is required:
- "classification": one of "benign", "malicious"; whether the events show attacker activity the \
question is about
- "confidence": a number; how sure you are, from 0 to 1
- "cited_event_ids": a list of strings; the ids of the events your answer rests on, without their \
brackets
- "answer_set": a list of strings; the answer itself, as the question below asks for it
- "rationale": a string; one or two sentences on how the cited events answer the question
- "has_abstained": true or false; true when the events do not answer the question

Question: question PL-1

answer_set: the values the question asks for (addresses, accounts, hosts, paths), each written \
exactly as it appears in the events.

Events (2):
[fox/vpn/openvpn.log:12] login
[fox/web/access.log:40] GET /"""
"""verdict-prompt-v2 as every run before the other templates read it, byte for byte."""

VERDICT_PROMPT_V2_DIGEST_BY_QUERY = {
    ("PL-1", QueryClass.POINT_LOOKUP): (
        "7761c891d312f83cd7725d2be18026aba40c040e1a91b0b87a15007d8d39efef"
    ),
    ("PR-1", QueryClass.PRECEDENT): (
        "2ae2b0af8742b9a6ec54991f039294edec1fe19d55bd268f45197509524de9b7"
    ),
    ("CH-1", QueryClass.CHAIN): "6b10a3ee8cabd99544299fb898d3707c0c56f4d4cff7d661e2afeb474df56d26",
}
"""Taken with the runs and steps listed out of order, so the sorted lists are pinned too."""


def lines_of(text: str) -> list[str]:
    return text.splitlines()


def test_the_default_prompt_is_verdict_prompt_v2_word_for_word() -> None:
    """A trail line and a pasted reply are keyed by the prompt's digest, so a default run must
    keep building the very text every earlier run was answered on."""
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert DEFAULT_PROMPT_TEMPLATE.template_id == PROMPT_TEMPLATE_ID == "verdict-prompt-v2"
    assert prompt.full_text == VERDICT_PROMPT_V2_POINT_LOOKUP
    assert build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY, DEFAULT_PROMPT_TEMPLATE) == prompt


@pytest.mark.parametrize(("query_id", "query_class"), list(VERDICT_PROMPT_V2_DIGEST_BY_QUERY))
def test_the_default_prompt_of_every_class_keeps_its_digest(
    query_id: str, query_class: QueryClass
) -> None:
    unsorted = AnswerVocabulary(
        run_noun="testbed", run_ids=("harrison", "fox"), step_labels=("wpscan", "dirb")
    )

    prompt = build_prompt(make_query(query_id, query_class), EVIDENCE, unsorted)

    assert digest_of_prompt(prompt) == VERDICT_PROMPT_V2_DIGEST_BY_QUERY[(query_id, query_class)]


def test_the_rationale_first_template_asks_for_the_classification_last() -> None:
    block = verdict_schema_block(RATIONALE_FIRST_PROMPT_TEMPLATE)

    named = [line.split('"')[1] for line in block.splitlines() if line.startswith('- "')]
    assert named == [
        "rationale",
        "cited_event_ids",
        "answer_set",
        "has_abstained",
        "confidence",
        "classification",
    ]
    assert block.endswith(
        "Write the keys in the order listed, rationale first and classification last."
    )


def test_the_rationale_first_template_changes_only_the_order_and_says_so() -> None:
    """v3 is v2 with its keys reordered and one sentence added, so a difference between the two is
    a difference of order and nothing else."""
    v2 = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)
    v3 = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY, RATIONALE_FIRST_PROMPT_TEMPLATE)

    added = [line for line in lines_of(v3.full_text) if line not in lines_of(v2.full_text)]
    assert added == [RATIONALE_FIRST_PROMPT_TEMPLATE.key_order_instruction]
    assert sorted(lines_of(v3.full_text)) == sorted([*lines_of(v2.full_text), *added])
    assert v3.user_text == v2.user_text


def test_the_triage_template_is_the_rationale_first_one_with_a_definition_of_malicious() -> None:
    v3 = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY, RATIONALE_FIRST_PROMPT_TEMPLATE)
    v4 = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY, TRIAGE_PROMPT_TEMPLATE)

    added = [line for line in lines_of(v4.system_text) if line not in lines_of(v3.system_text)]
    assert added == [TRIAGE_PROMPT_TEMPLATE.classification_rule]
    assert v4.system_text.replace(f"{added[0]}\n", "") == v3.system_text
    assert "even when each line alone looks routine" in v4.system_text
    assert v4.user_text == v3.user_text


def test_each_template_is_found_by_its_own_id() -> None:
    assert sorted(PROMPT_TEMPLATES) == [
        "verdict-prompt-v2",
        "verdict-prompt-v3",
        "verdict-prompt-v4",
    ]
    assert all(template.template_id == name for name, template in PROMPT_TEMPLATES.items())


@pytest.mark.parametrize(
    "reply_key_order",
    [
        ("rationale", "cited_event_ids", "answer_set", "has_abstained", "confidence"),
        ("rationale", "cited_event_ids", "answer_set", "has_abstained", "confidence", "rationale"),
        (
            "rationale",
            "cited_event_ids",
            "answer_set",
            "has_abstained",
            "confidence",
            "classification",
            "severity",
        ),
    ],
    ids=["a field left out", "a field twice", "a field Verdict does not have"],
)
def test_a_template_that_does_not_ask_for_each_field_once_is_refused(
    reply_key_order: tuple[str, ...],
) -> None:
    """The parser requires every field and allows no other: such a reply could never be read."""
    template = replace(RATIONALE_FIRST_PROMPT_TEMPLATE, reply_key_order=reply_key_order)

    with pytest.raises(InvalidConfigurationError, match="verdict-prompt-v3 asks for"):
        verdict_schema_block(template)


def test_a_reply_in_the_rationale_first_order_reads_as_the_same_verdict() -> None:
    """One parser serves every template: the keys of a JSON object have no order."""
    values: dict[str, object] = {
        "classification": "malicious",
        "confidence": 0.8,
        "cited_event_ids": ["fox/web/access.log:40"],
        "answer_set": ["GET /"],
        "rationale": "the request is the scan the question asks about",
        "has_abstained": False,
    }
    in_order = {name: values[name] for name in RATIONALE_FIRST_PROMPT_TEMPLATE.reply_key_order}

    def read(payload: dict[str, object]) -> Verdict:
        return read_verdict(VerdictResponse(query_id="PL-1", raw_text=json.dumps(payload)))

    assert list(in_order)[-1] == "classification"
    assert read(in_order) == read(values)


def test_the_notes_call_reads_the_verdict_prompts_question_and_events_as_they_are() -> None:
    """Built from the finished prompt, so both calls see the events a one-call run would."""
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY, RATIONALE_FIRST_PROMPT_TEMPLATE)

    notes = event_notes_prompt(prompt)

    assert notes.user_text == prompt.user_text
    assert "one line for each event you would cite" in notes.system_text
    assert "no answer, no classification and no JSON" in notes.system_text
    assert "Reply with one JSON object" not in notes.system_text


def test_the_verdict_call_reads_the_notes_after_the_events() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    with_notes = prompt_with_event_notes(prompt, "- [fox/web/access.log:40] a GET of the root\n")

    assert with_notes.system_text == prompt.system_text
    assert with_notes.user_text == (
        f"{prompt.user_text}\n\nNotes you wrote on these events before this reply:\n"
        "- [fox/web/access.log:40] a GET of the root"
    )


def test_no_notes_are_said_rather_than_left_blank() -> None:
    prompt = build_prompt(make_query("PL-1"), EVIDENCE, VOCABULARY)

    assert prompt_with_event_notes(prompt, "  \n").user_text.endswith("\n(no notes)")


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
