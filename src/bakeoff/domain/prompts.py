"""The prompt a generator is handed: its rules, the verdict schema, the question and the evidence.

Invariant 1 of ARCHITECTURE.md section 4: the schema block is generated from the `Verdict`
dataclass, and the parser reads the same type, so the prompt and the parser cannot name a field
two ways. A field added to `Verdict` without a description here is refused rather than shown to
the model undocumented.

Where an answer is a label rather than a value the events hold (the steps of a chain, the runs
that repeat a technique), the prompt lists the names the corpus uses (`AnswerVocabulary`). Scoring
an answer set against names the model was never told would measure its guessing of a vocabulary,
not its reading of the evidence.

**The template is chosen per run, and v2 stays the default** (`PromptTemplate`). Shown exactly the
gold events (C0), Qwen3-8B at temperature 0 answered the question right yet labelled 8 of 10
attacks benign. v2 asks for the keys in `Verdict`'s own order, `classification` first, so the
model commits to a label before it writes its rationale or chooses its evidence. v3 asks for the
same keys with the rationale first and the classification last, and says so; v4 adds a triage
definition of malicious. Every template asks for every field of `Verdict` and no other, so one
parser reads each template's reply: a JSON object's keys have no order.

The same hypothesis can be tested in two calls (`event_notes_prompt`, `prompt_with_event_notes`):
the model first notes what each event it would cite shows, then is put the verdict prompt with
those notes after the events. Both are built from the finished verdict prompt, in any template.
"""

from __future__ import annotations

import hashlib
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.verdicts import Verdict

PROMPT_TEMPLATE_ID: Final = "verdict-prompt-v2"
"""The default template's id. Each template's id enters the config hash
(`RunConfiguration.prompt_template_id`). Change it with the wording."""

RATIONALE_FIRST_PROMPT_TEMPLATE_ID: Final = "verdict-prompt-v3"
TRIAGE_PROMPT_TEMPLATE_ID: Final = "verdict-prompt-v4"

NO_PROMPT_TEMPLATE_ID: Final = "no_prompt"
"""What a verdict row names as its prompt when nothing read one: C1 and C2 decide without a
generator, so they share a cell with the arms whatever model and prompt those were put to."""

EVIDENCE_BLOCK_FORMAT: Final = "bracketed_event_id_lines"
"""Enters the config hash (`RunConfiguration.evidence_block_format`)."""

TRUNCATION_MARKER: Final = " [truncated]"
"""Protocol `evidence.per_event_token_cap` asks for a visible marker: an event cut silently reads
as a whole event that happens to say less."""

_FIELD_DESCRIPTIONS: Final[Mapping[str, str]] = {
    "classification": "whether the events show attacker activity the question is about",
    "confidence": "how sure you are, from 0 to 1",
    "cited_event_ids": "the ids of the events your answer rests on, without their brackets",
    "answer_set": "the answer itself, as the question below asks for it",
    "rationale": "one or two sentences on how the cited events answer the question",
    "has_abstained": "true when the events do not answer the question",
}


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """One wording of the verdict prompt, named by the id a run records and hashes."""

    template_id: str
    reply_key_order: tuple[str, ...]
    """The order the schema block lists `Verdict`'s fields in: every one of them, each once."""
    key_order_instruction: str | None = None
    """Said after the list when the model is to write the keys in the order listed."""
    classification_rule: str | None = None
    """A rule of its own on what to call malicious, after the rules on citing and abstaining."""


DEFAULT_PROMPT_TEMPLATE: Final = PromptTemplate(
    template_id=PROMPT_TEMPLATE_ID, reply_key_order=tuple(field.name for field in fields(Verdict))
)

RATIONALE_FIRST_PROMPT_TEMPLATE: Final = PromptTemplate(
    template_id=RATIONALE_FIRST_PROMPT_TEMPLATE_ID,
    reply_key_order=(
        "rationale",
        "cited_event_ids",
        "answer_set",
        "has_abstained",
        "confidence",
        "classification",
    ),
    key_order_instruction=(
        "Write the keys in the order listed, rationale first and classification last."
    ),
)

TRIAGE_PROMPT_TEMPLATE: Final = PromptTemplate(
    template_id=TRIAGE_PROMPT_TEMPLATE_ID,
    reply_key_order=RATIONALE_FIRST_PROMPT_TEMPLATE.reply_key_order,
    key_order_instruction=RATIONALE_FIRST_PROMPT_TEMPLATE.key_order_instruction,
    classification_rule=(
        "- classification is a triage call: set it to malicious when the activity the question "
        "asks about is part of an intrusion (reconnaissance such as scans, traceroutes, "
        "enumeration or bursts of failed or not-found requests; exploitation; credential misuse; "
        "privilege escalation; lateral movement; persistence; exfiltration), even when each line "
        "alone looks routine. Set it to benign when it is ordinary operation."
    ),
)

PROMPT_TEMPLATES: Final[Mapping[str, PromptTemplate]] = {
    template.template_id: template
    for template in (
        DEFAULT_PROMPT_TEMPLATE,
        RATIONALE_FIRST_PROMPT_TEMPLATE,
        TRIAGE_PROMPT_TEMPLATE,
    )
}

EVENT_NOTES_PROMPT_ID: Final = "event-notes-v1"
"""Names the wording of the notes a two-call generator asks for first (`event_notes_prompt`) and
hands to its verdict call (`prompt_with_event_notes`). The verdict prompt's own id does not cover
it, so the generator names it in the model's recorded identity. Change it with the wording."""

_EVENT_NOTES_INSTRUCTIONS: Final = "\n".join(
    [
        "You assist a SOC analyst. You are given a question about security logs and the log "
        "events retrieved for it. Before the question is answered, say what the events show.",
        "- Write one line for each event you would cite in answering the question: a dash, the "
        "event's id in square brackets as it is shown, then what that event shows.",
        "- Write nothing but those lines: no answer, no classification and no JSON.",
    ]
)
_EVENT_NOTES_HEADING: Final = "Notes you wrote on these events before this reply:"
_NO_EVENT_NOTES: Final = "(no notes)"


@dataclass(frozen=True, slots=True)
class AnswerVocabulary:
    """The names an answer may use where the answer is a label, as the corpus spells them."""

    run_noun: str
    """What the corpus calls one attack run, e.g. `testbed`."""
    run_ids: tuple[str, ...]
    step_labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceLine:
    event_id: str
    timestamp_utc: datetime
    text: str


@dataclass(frozen=True, slots=True)
class Prompt:
    system_text: str
    user_text: str

    @property
    def full_text(self) -> str:
        """Both parts as one text, for a transcript pasted by hand and for counting tokens."""
        return f"{self.system_text}\n\n{self.user_text}"


def digest_of_prompt(prompt: Prompt) -> str:
    """The exact text a generator reads, as one value: a reply belongs to this text and no other,
    whether it was pasted by hand or kept on a generation trail."""
    return hashlib.sha256(prompt.full_text.encode("utf-8")).hexdigest()


def verdict_schema_block(template: PromptTemplate = DEFAULT_PROMPT_TEMPLATE) -> str:
    """The reply format, read off `Verdict`'s own fields and types in the template's order.

    A template that leaves a field out, or names one `Verdict` does not have, is refused: the
    parser requires every field and allows no other, so the model would be asked for a reply that
    can never be read.
    """
    hints = typing.get_type_hints(Verdict)
    field_names = [field.name for field in fields(Verdict)]
    if sorted(template.reply_key_order) != sorted(field_names):
        raise InvalidConfigurationError(
            f"{template.template_id} asks for {list(template.reply_key_order)}, not each of "
            f"Verdict's fields {field_names} once"
        )
    lines = ["Reply with one JSON object and nothing else. Every key is required:"]
    for name in template.reply_key_order:
        description = _FIELD_DESCRIPTIONS.get(name)
        if description is None:
            raise InvalidConfigurationError(
                f"Verdict.{name} has no description in the prompt template"
            )
        lines.append(f'- "{name}": {_json_type_of(hints[name])}; {description}')
    if template.key_order_instruction is not None:
        lines.append(template.key_order_instruction)
    return "\n".join(lines)


def build_prompt(
    query: EvaluationQuery,
    evidence: Sequence[EvidenceLine],
    vocabulary: AnswerVocabulary,
    template: PromptTemplate = DEFAULT_PROMPT_TEMPLATE,
) -> Prompt:
    """The evidence arrives in the order it is shown (`evidence.ordering`), already capped."""
    rules = [
        "You assist a SOC analyst. You are given a question about security logs and the log "
        "events retrieved for it. Answer from these events alone.",
        "- Cite each event your answer rests on by its id: the text inside the square "
        "brackets at the start of its line, written without the brackets. Cite nothing you "
        "were not shown.",
        "- If the events do not answer the question, set has_abstained to true, leave "
        "answer_set and cited_event_ids empty and say why in rationale.",
    ]
    if template.classification_rule is not None:
        rules.append(template.classification_rule)
    system_text = "\n".join([*rules, "", verdict_schema_block(template)])
    block = "\n".join(f"[{line.event_id}] {line.text}" for line in evidence) or "(no events)"
    user_text = "\n".join(
        [
            f"Question: {query.text}",
            "",
            _answer_instruction(query.query_class, vocabulary),
            "",
            f"Events ({len(evidence)}):",
            block,
        ]
    )
    return Prompt(system_text=system_text, user_text=user_text)


def event_notes_prompt(prompt: Prompt) -> Prompt:
    """The first of two calls: the verdict prompt's question and events, asked for notes on what
    each event shows rather than for a verdict.

    Built from the finished verdict prompt rather than from the evidence, so both calls read the
    events exactly as a one-call run shows them, cut and ordered once, by the runner.
    """
    return Prompt(system_text=_EVENT_NOTES_INSTRUCTIONS, user_text=prompt.user_text)


def prompt_with_event_notes(prompt: Prompt, notes: str) -> Prompt:
    """The second of two calls: the verdict prompt, with the first call's notes after the events."""
    return Prompt(
        system_text=prompt.system_text,
        user_text="\n".join(
            [prompt.user_text, "", _EVENT_NOTES_HEADING, notes.strip() or _NO_EVENT_NOTES]
        ),
    )


def cap_text_to_tokens(text: str, token_cap: int, count_tokens: Callable[[str], int]) -> str:
    """The longest word prefix that fits the cap with the marker, or the text if it fits whole.

    Cut on words and measured with the model's own count, never estimated: the cap is a number of
    that model's tokens (`evidence.per_event_token_cap`). When not even the first word fits, it is
    cut inside, by characters: a log line can open with one long unbroken token (an encoded
    payload, a URL), and cutting only on words would leave the event as the marker alone. Only a
    cap smaller than the marker itself leaves no text.
    """
    if count_tokens(text) <= token_cap:
        return text

    def is_within_cap_with_marker(kept_text: str) -> bool:
        return count_tokens(kept_text + TRUNCATION_MARKER) <= token_cap

    words = text.split()
    kept_word_count = _longest_length_within_cap(
        len(words), lambda word_count: is_within_cap_with_marker(" ".join(words[:word_count]))
    )
    if kept_word_count > 0 or not words:
        return " ".join(words[:kept_word_count]) + TRUNCATION_MARKER
    first_word = words[0]
    kept_character_count = _longest_length_within_cap(
        len(first_word),
        lambda character_count: is_within_cap_with_marker(first_word[:character_count]),
    )
    return first_word[:kept_character_count] + TRUNCATION_MARKER


def _longest_length_within_cap(
    too_long_length: int, is_length_within_cap: Callable[[int], bool]
) -> int:
    """A binary search between length zero, taken to fit, and `too_long_length`, taken not to."""
    kept_length = 0
    while too_long_length - kept_length > 1:
        middle = (kept_length + too_long_length) // 2
        if is_length_within_cap(middle):
            kept_length = middle
        else:
            too_long_length = middle
    return kept_length


def _answer_instruction(query_class: QueryClass, vocabulary: AnswerVocabulary) -> str:
    if query_class is QueryClass.POINT_LOOKUP:
        return (
            "answer_set: the values the question asks for (addresses, accounts, hosts, paths), "
            "each written exactly as it appears in the events."
        )
    if query_class is QueryClass.PRECEDENT:
        return (
            f"answer_set: every other {vocabulary.run_noun} in which the same technique appears, "
            f"named from this list: {_alphabetical_list(vocabulary.run_ids)}. Event ids and host "
            f"names show which {vocabulary.run_noun} an event came from."
        )
    return (
        "answer_set: the attack steps the events show, in the order they happened, named only "
        f"from this list (alphabetical): {_alphabetical_list(vocabulary.step_labels)}. Cite at "
        "least one event for each step."
    )


def _alphabetical_list(names: Sequence[str]) -> str:
    # Never the corpus's own order: a loader lists the steps roughly as the attack ran them, so
    # that list would hand the model the very order a chain is scored on (`order_agreement_tau`),
    # and a copied list would score as reading the evidence. The runs are sorted too, so that no
    # list in the prompt carries an order the loader gave it.
    return ", ".join(sorted(names))


def _json_type_of(hint: object) -> str:
    if isinstance(hint, type) and issubclass(hint, Enum):
        return "one of " + ", ".join(f'"{member.value}"' for member in hint)
    json_type_by_hint: Mapping[object, str] = {
        str: "a string",
        float: "a number",
        bool: "true or false",
        tuple[str, ...]: "a list of strings",
    }
    if hint not in json_type_by_hint:
        raise InvalidConfigurationError(f"the prompt cannot describe a Verdict field of {hint}")
    return json_type_by_hint[hint]
