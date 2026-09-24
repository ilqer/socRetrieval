"""The prompt a generator is handed: its rules, the verdict schema, the question and the evidence.

Invariant 1 of ARCHITECTURE.md section 4: the schema block is generated from the `Verdict`
dataclass, and the parser reads the same type, so the prompt and the parser cannot name a field
two ways. A field added to `Verdict` without a description here is refused rather than shown to
the model undocumented.

Where an answer is a label rather than a value the events hold (the steps of a chain, the runs
that repeat a technique), the prompt lists the names the corpus uses (`AnswerVocabulary`). Scoring
an answer set against names the model was never told would measure its guessing of a vocabulary,
not its reading of the evidence.
"""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.verdicts import Verdict

PROMPT_TEMPLATE_ID: Final = "verdict-prompt-v1"
"""Enters the config hash (`RunConfiguration.prompt_template_id`). Change it with the wording."""

EVIDENCE_BLOCK_FORMAT: Final = "bracketed_event_id_lines"
"""Enters the config hash (`RunConfiguration.evidence_block_format`)."""

TRUNCATION_MARKER: Final = " [truncated]"
"""Protocol `evidence.per_event_token_cap` asks for a visible marker: an event cut silently reads
as a whole event that happens to say less."""

_FIELD_DESCRIPTIONS: Final[Mapping[str, str]] = {
    "classification": "whether the events show attacker activity the question is about",
    "confidence": "how sure you are, from 0 to 1",
    "cited_event_ids": "the ids of the events your answer rests on, exactly as shown in brackets",
    "answer_set": "the answer itself, as the question below asks for it",
    "rationale": "one or two sentences on how the cited events answer the question",
    "has_abstained": "true when the events do not answer the question",
}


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


def verdict_schema_block() -> str:
    """The reply format, read off `Verdict`'s own fields and types."""
    hints = typing.get_type_hints(Verdict)
    lines = ["Reply with one JSON object and nothing else. Every key is required:"]
    for field in fields(Verdict):
        description = _FIELD_DESCRIPTIONS.get(field.name)
        if description is None:
            raise InvalidConfigurationError(
                f"Verdict.{field.name} has no description in the prompt template"
            )
        lines.append(f'- "{field.name}": {_json_type_of(hints[field.name])}; {description}')
    return "\n".join(lines)


def build_prompt(
    query: EvaluationQuery, evidence: Sequence[EvidenceLine], vocabulary: AnswerVocabulary
) -> Prompt:
    """The evidence arrives in the order it is shown (`evidence.ordering`), already capped."""
    system_text = "\n".join(
        [
            "You assist a SOC analyst. You are given a question about security logs and the log "
            "events retrieved for it. Answer from these events alone.",
            "- Cite each event your answer rests on by its id, exactly as written in brackets, "
            "and cite nothing you were not shown.",
            "- If the events do not answer the question, set has_abstained to true, leave "
            "answer_set empty and say why in rationale.",
            "",
            verdict_schema_block(),
        ]
    )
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


def cap_text_to_tokens(text: str, token_cap: int, count_tokens: Callable[[str], int]) -> str:
    """The longest word prefix that fits the cap with the marker, or the text if it fits whole.

    Cut on words and measured with the model's own count, never estimated: the cap is a number of
    that model's tokens (`evidence.per_event_token_cap`).
    """
    if count_tokens(text) <= token_cap:
        return text
    words = text.split()
    kept_word_count, too_many_word_count = 0, len(words)
    while too_many_word_count - kept_word_count > 1:
        middle = (kept_word_count + too_many_word_count) // 2
        if count_tokens(" ".join(words[:middle]) + TRUNCATION_MARKER) <= token_cap:
            kept_word_count = middle
        else:
            too_many_word_count = middle
    return " ".join(words[:kept_word_count]) + TRUNCATION_MARKER


def _answer_instruction(query_class: QueryClass, vocabulary: AnswerVocabulary) -> str:
    if query_class is QueryClass.POINT_LOOKUP:
        return (
            "answer_set: the values the question asks for (addresses, accounts, hosts, paths), "
            "each written exactly as it appears in the events."
        )
    if query_class is QueryClass.PRECEDENT:
        return (
            f"answer_set: every other {vocabulary.run_noun} in which the same technique appears, "
            f"named from this list: {', '.join(vocabulary.run_ids)}. Event ids and host names "
            f"show which {vocabulary.run_noun} an event came from."
        )
    return (
        "answer_set: the attack steps the events show, in the order they happened, named only "
        f"from this list: {', '.join(vocabulary.step_labels)}. Cite at least one event for each "
        "step."
    )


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
