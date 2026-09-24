"""What a model replied, read into a `Verdict` against the schema the prompt showed it.

`VerdictResponse` is the wire DTO of ARCHITECTURE.md section 5.1: the raw text before validation.
Every key of `Verdict` is required and no other is allowed, and each value must have the field's
type, read off `Verdict` itself as the prompt's schema block is (`domain/prompts.py`). A reply that
fails any of this is refused by name, never dropped: a silently skipped case shrinks the cell and
flatters the arm that produced the unreadable reply.

Two wrappers are removed before reading, because instruct models add them unasked: a reasoning
block (`<think>...</think>`, which Qwen3 emits) and a Markdown code fence around the JSON.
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
_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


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
        return Verdict(**typing.cast("dict[str, typing.Any]", values))
    except InvalidConfigurationError as invalid:
        raise VerdictSchemaViolationError(f"{response.query_id}: {invalid}") from invalid


def _json_object_in(response: VerdictResponse) -> Mapping[str, object]:
    text = _REASONING_BLOCK.sub("", response.raw_text).strip()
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
        return tuple(value)
    raise VerdictSchemaViolationError(f"{query_id}: {name} is {value!r}, which is not {hint}")
