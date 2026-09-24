"""What a model replied, read into a `Verdict` against the schema the prompt showed it.

`VerdictResponse` is the wire DTO of ARCHITECTURE.md section 5.1: the raw text before validation.
Every key of `Verdict` is required and no other is allowed, and each value must have the field's
type, read off `Verdict` itself as the prompt's schema block is (`domain/prompts.py`). A reply that
fails any of this is refused by name, never dropped: a silently skipped case shrinks the cell and
flatters the arm that produced the unreadable reply.

Two wrappers are removed before reading, because instruct models add them unasked: a reasoning
block (`<think>...</think>`, which Qwen3 emits) and a Markdown code fence around the JSON. A
reasoning block that never closes is refused instead: the reply was cut off while the model was
still thinking, and a JSON object in there is a draft, not the verdict.

Each listed name is read without the wrapping a model copies from the prompt: the evidence lines
are `[id] text`, so a model may cite `[id]`, and reading that as written would count a grounded
citation as hallucinated.
"""

from __future__ import annotations

import json
import re
import typing
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError, VerdictSchemaViolationError
from bakeoff.domain.verdicts import Verdict

_REASONING_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_REASONING_BLOCK_OPENING = "<think>"
_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_QUOTE_CHARACTERS = "\"'`"


@dataclass(frozen=True, slots=True)
class VerdictResponse:
    query_id: str
    raw_text: str


def read_verdict(response: VerdictResponse) -> Verdict:
    payload = _json_object_in(response)
    names = [field.name for field in fields(Verdict)]
    missing = [name for name in names if name not in payload]
    unexpected = sorted(set(payload) - set(names))
    if missing or unexpected:
        raise VerdictSchemaViolationError(
            f"{response.query_id}: the reply is missing {missing} and has unexpected {unexpected}"
        )
    hints = typing.get_type_hints(Verdict)
    values = {name: _typed(response.query_id, name, payload[name], hints[name]) for name in names}
    try:
        # Each value was just checked against the field's own type, which mypy cannot follow
        # through a mapping keyed by field name.
        verdict = Verdict(**typing.cast("dict[str, typing.Any]", values))
    except InvalidConfigurationError as invalid:
        raise VerdictSchemaViolationError(f"{response.query_id}: {invalid}") from invalid
    _refuse_an_abstention_that_answers(response.query_id, verdict)
    return verdict


def _refuse_an_abstention_that_answers(query_id: str, verdict: Verdict) -> None:
    """AbstentionCarriesNoAnswer, as the prompt states it: an abstaining reply leaves `answer_set`
    and `cited_event_ids` empty. Read as written, one that still answers would count as abstaining
    and still collect answer-set and citation credit for the answer it hedged on, so it is refused,
    which the run counts as an unreadable reply, rather than scored as either."""
    if verdict.has_abstained and (verdict.answer_set or verdict.cited_event_ids):
        raise VerdictSchemaViolationError(
            f"{query_id}: the reply abstains yet answers {list(verdict.answer_set)} citing "
            f"{list(verdict.cited_event_ids)}; an abstention carries no answer"
        )


def reply_without_reasoning(query_id: str, raw_text: str) -> str:
    """A reply with its closed reasoning blocks removed. One that opens a block it never closes is
    refused: it was cut off while the model was still thinking, before it answered anything."""
    text = _REASONING_BLOCK.sub("", raw_text)
    if _REASONING_BLOCK_OPENING in text:
        raise VerdictSchemaViolationError(
            f"{query_id}: the reply opens a reasoning block it never closes, so it was "
            "cut off before its answer"
        )
    return text.strip()


def _json_object_in(response: VerdictResponse) -> Mapping[str, object]:
    text = reply_without_reasoning(response.query_id, response.raw_text)
    fenced = _FENCED_BLOCK.search(text)
    if fenced is not None:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise VerdictSchemaViolationError(f"{response.query_id}: the reply holds no JSON object")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as malformed:
        raise VerdictSchemaViolationError(
            f"{response.query_id}: the reply is not valid JSON: {malformed}"
        ) from malformed
    if not isinstance(payload, dict):
        raise VerdictSchemaViolationError(f"{response.query_id}: the reply is not a JSON object")
    return payload


def _typed(query_id: str, name: str, value: object, hint: object) -> object:
    if isinstance(hint, type) and issubclass(hint, Enum):
        allowed = {member.value: member for member in hint}
        if value not in allowed:
            raise VerdictSchemaViolationError(
                f"{query_id}: {name} is {value!r}, not one of {sorted(allowed)}"
            )
        return allowed[value]
    if hint is bool and isinstance(value, bool):
        return value
    if hint is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if hint is str and isinstance(value, str):
        return value
    if (
        hint == tuple[str, ...]
        and isinstance(value, list)
        and all(isinstance(item, str) for item in value)
    ):
        return tuple(_unwrapped(item) for item in value)
    raise VerdictSchemaViolationError(f"{query_id}: {name} is {value!r}, which is not {hint}")


def _unwrapped(listed_name: str) -> str:
    """A name without the whitespace, one pair of quotes and one pair of square brackets a model
    wraps it in. Every list in the schema holds names copied from the prompt (event ids, values,
    step and run names), and none of them is spelled with an outer pair of either."""
    text = listed_name.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in _QUOTE_CHARACTERS:
        text = text[1:-1].strip()
    if len(text) >= 2 and text[0] == "[" and text[-1] == "]":
        text = text[1:-1].strip()
    return text
