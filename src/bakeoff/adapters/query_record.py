"""The ground-truth JSONL: one authored query per line, abbreviated keys as written on disk.

`QueryRecord` is a wire DTO. It mirrors the disk schema key for key (`ts`, `abstain`, `op`, and the
short predicate field names), carries the line it came from, and does nothing but hold data.
`to_evaluation_query` is the single edge where the wire vocabulary becomes the domain's, so a
rename on either side is a change to this file and to nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError, MalformedQueryRecordError
from bakeoff.domain.events import NORMALISED_FIELD_NAMES
from bakeoff.domain.instants import parse_zoned_instant
from bakeoff.domain.queries import (
    ComparisonOperator,
    EvaluationQuery,
    ExpectedOutcome,
    FieldPredicate,
    PredicateCombinator,
    PredicateCondition,
    QueryAnchor,
    QueryClass,
    QueryProvenance,
    SeedIncident,
)
from bakeoff.domain.verdicts import VerdictClassification

WIRE_TO_DOMAIN_FIELD: Final[Mapping[str, str]] = {
    "ts": "timestamp_utc",
    "host": "host_name",
    "user": "user_name",
    "process": "process_name",
    "src_ip": "source_ip",
    "dst_ip": "destination_ip",
}
"""The short names an author writes in a predicate. A field the domain spells identically
(`message`, `severity`, ...) is written the same on the wire; the domain's longer spelling of an
abbreviated one (`source_ip`) is not accepted, so every field has exactly one spelling on disk."""

_WIRE_FIELD_NAMES: Final = frozenset(
    WIRE_TO_DOMAIN_FIELD.keys() | (set(NORMALISED_FIELD_NAMES) - set(WIRE_TO_DOMAIN_FIELD.values()))
)

type WireValue = str | tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnchorRecord:
    event_id: str
    ts: str


@dataclass(frozen=True, slots=True)
class ConditionRecord:
    field: str
    op: str
    value: WireValue


@dataclass(frozen=True, slots=True)
class PredicateRecord:
    combinator: str
    conditions: tuple[ConditionRecord, ...]


@dataclass(frozen=True, slots=True)
class SeedRecord:
    event_ids: tuple[str, ...]
    step_labels: tuple[str, ...]
    run_id: str


@dataclass(frozen=True, slots=True)
class ExpectedRecord:
    classification: str
    answer_set: tuple[str, ...]
    abstain: bool


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    author: str
    paraphrase_of: str | None
    second_annotator: str | None


@dataclass(frozen=True, slots=True)
class QueryRecord:
    line_number: int
    query_id: str
    class_: str
    corpus: str
    min_rung: int
    text: str
    anchor: AnchorRecord
    predicate: PredicateRecord | None
    seed: SeedRecord | None
    expected: ExpectedRecord
    hard_negative_ids: tuple[str, ...]
    provenance: ProvenanceRecord


def read_query_file(path: Path) -> tuple[EvaluationQuery, ...]:
    """Reads and maps every query of a ground-truth JSONL file; blank lines are ignored."""
    queries: list[EvaluationQuery] = []
    for line_number, text in enumerate(path.read_text().splitlines(), start=1):
        if text.strip():
            queries.append(to_evaluation_query(parse_query_record(line_number, text)))
    return tuple(queries)


def parse_query_record(line_number: int, text: str) -> QueryRecord:
    """Checks one line against the wire schema.

    Every key is required and no other key is allowed, so a misspelt key cannot silently disable
    a check.
    """
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as malformed:
        raise MalformedQueryRecordError(f"line {line_number}: not JSON ({malformed.msg})") from None
    record = _Fields(decoded, line_number, "the record")
    parsed = QueryRecord(
        line_number=line_number,
        query_id=record.text("query_id"),
        class_=record.text("class"),
        corpus=record.text("corpus"),
        min_rung=record.integer("min_rung"),
        text=record.text("text"),
        anchor=_parse_anchor(record.child("anchor")),
        predicate=_parse_predicate(record.optional_child("predicate")),
        seed=_parse_seed(record.optional_child("seed")),
        expected=_parse_expected(record.child("expected")),
        hard_negative_ids=record.texts("hard_negative_ids"),
        provenance=_parse_provenance(record.child("provenance")),
    )
    record.finish()
    return parsed


def to_evaluation_query(record: QueryRecord) -> EvaluationQuery:
    """The edge mapper: wire keys in, domain types out."""
    line = record.line_number
    try:
        return EvaluationQuery(
            query_id=record.query_id,
            query_class=_enum_member(QueryClass, record.class_, "class", line),
            corpus_id=record.corpus,
            minimum_rung=record.min_rung,
            text=record.text,
            anchor=QueryAnchor(record.anchor.event_id, _anchor_instant(record)),
            expected=ExpectedOutcome(
                classification=_enum_member(
                    VerdictClassification, record.expected.classification, "classification", line
                ),
                answer_set=record.expected.answer_set,
                should_abstain=record.expected.abstain,
            ),
            provenance=QueryProvenance(
                author=record.provenance.author,
                paraphrase_of=record.provenance.paraphrase_of,
                second_annotator=record.provenance.second_annotator,
            ),
            hard_negative_ids=record.hard_negative_ids,
            predicate=_to_predicate(record.predicate, line),
            seed=_to_seed(record.seed),
        )
    except InvalidConfigurationError as invalid:
        raise MalformedQueryRecordError(f"line {line}: {invalid}") from invalid


def _anchor_instant(record: QueryRecord) -> datetime:
    try:
        return parse_zoned_instant(record.anchor.ts)
    except InvalidConfigurationError as invalid:
        raise MalformedQueryRecordError(
            f"line {record.line_number}: anchor ts: {invalid}"
        ) from invalid


def _to_seed(seed: SeedRecord | None) -> SeedIncident | None:
    if seed is None:
        return None
    return SeedIncident(run_id=seed.run_id, event_ids=seed.event_ids, step_labels=seed.step_labels)


def _to_predicate(record: PredicateRecord | None, line_number: int) -> FieldPredicate | None:
    if record is None:
        return None
    return FieldPredicate(
        combinator=_enum_member(PredicateCombinator, record.combinator, "predicate", line_number),
        conditions=tuple(_to_condition(condition, line_number) for condition in record.conditions),
    )


def _to_condition(record: ConditionRecord, line_number: int) -> PredicateCondition:
    if record.field not in _WIRE_FIELD_NAMES:
        raise MalformedQueryRecordError(
            f"line {line_number}: {record.field!r} is not a predicate field; "
            f"write one of {sorted(_WIRE_FIELD_NAMES)}"
        )
    operator = _enum_member(ComparisonOperator, record.op, "op", line_number)
    takes_list = operator in (ComparisonOperator.BETWEEN, ComparisonOperator.IS_ONE_OF)
    if takes_list and isinstance(record.value, str):
        raise MalformedQueryRecordError(
            f"line {line_number}: {operator.value} on {record.field} takes a list of values"
        )
    if not takes_list and not isinstance(record.value, str):
        raise MalformedQueryRecordError(
            f"line {line_number}: {operator.value} on {record.field} takes one text value"
        )
    values = (record.value,) if isinstance(record.value, str) else record.value
    return PredicateCondition(
        WIRE_TO_DOMAIN_FIELD.get(record.field, record.field), operator, values
    )


def _enum_member[MemberT: Enum](
    enum_type: type[MemberT], wire_value: str, key: str, line_number: int
) -> MemberT:
    for member in enum_type:
        if member.value == wire_value:
            return member
    allowed = [member.value for member in enum_type]
    raise MalformedQueryRecordError(
        f"line {line_number}: {key} {wire_value!r} is not one of {allowed}"
    )


def _parse_anchor(fields: _Fields) -> AnchorRecord:
    anchor = AnchorRecord(event_id=fields.text("event_id"), ts=fields.text("ts"))
    fields.finish()
    return anchor


def _parse_predicate(fields: _Fields | None) -> PredicateRecord | None:
    if fields is None:
        return None
    combinator, raw_conditions = fields.exactly_one_list(("all", "any"))
    conditions = tuple(_parse_condition(item) for item in raw_conditions)
    fields.finish()
    return PredicateRecord(combinator, conditions)


def _parse_condition(fields: _Fields) -> ConditionRecord:
    condition = ConditionRecord(
        field=fields.text("field"), op=fields.text("op"), value=fields.text_or_texts("value")
    )
    fields.finish()
    return condition


def _parse_seed(fields: _Fields | None) -> SeedRecord | None:
    if fields is None:
        return None
    seed = SeedRecord(
        event_ids=fields.texts("event_ids"),
        step_labels=fields.texts("step_labels"),
        run_id=fields.text("run_id"),
    )
    fields.finish()
    return seed


def _parse_expected(fields: _Fields) -> ExpectedRecord:
    expected = ExpectedRecord(
        classification=fields.text("classification"),
        answer_set=fields.texts("answer_set"),
        abstain=fields.flag("abstain"),
    )
    fields.finish()
    return expected


def _parse_provenance(fields: _Fields) -> ProvenanceRecord:
    provenance = ProvenanceRecord(
        author=fields.text("author"),
        paraphrase_of=fields.optional_text("paraphrase_of"),
        second_annotator=fields.optional_text("second_annotator"),
    )
    fields.finish()
    return provenance


class _Fields:
    """Reads a JSON object key by key and insists every key is taken, so extras are errors.

    Nested objects are handed out as further `_Fields`, each reporting the line it came from.
    """

    def __init__(self, decoded: object, line_number: int, where: str) -> None:
        if not isinstance(decoded, dict):
            raise MalformedQueryRecordError(f"line {line_number}: {where} must be a JSON object")
        self._pending: dict[str, object] = dict(decoded)
        self._line_number = line_number
        self._where = where

    def finish(self) -> None:
        if self._pending:
            raise MalformedQueryRecordError(
                f"line {self._line_number}: {self._where} has unknown keys {sorted(self._pending)}"
            )

    def text(self, key: str) -> str:
        value = self._take(key)
        if not isinstance(value, str):
            raise self._wrong(key, "text")
        return value

    def optional_text(self, key: str) -> str | None:
        value = self._take(key)
        if value is not None and not isinstance(value, str):
            raise self._wrong(key, "text or null")
        return value

    def integer(self, key: str) -> int:
        value = self._take(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._wrong(key, "an integer")
        return value

    def flag(self, key: str) -> bool:
        value = self._take(key)
        if not isinstance(value, bool):
            raise self._wrong(key, "true or false")
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        return self._as_texts(key, self._take(key))

    def text_or_texts(self, key: str) -> WireValue:
        value = self._take(key)
        if isinstance(value, str):
            return value
        return self._as_texts(key, value)

    def child(self, key: str) -> _Fields:
        return _Fields(self._take(key), self._line_number, key)

    def optional_child(self, key: str) -> _Fields | None:
        value = self._take(key)
        return None if value is None else _Fields(value, self._line_number, key)

    def exactly_one_list(self, keys: tuple[str, ...]) -> tuple[str, list[_Fields]]:
        present = [key for key in keys if key in self._pending]
        if len(present) != 1:
            raise MalformedQueryRecordError(
                f"line {self._line_number}: {self._where} needs exactly one of {list(keys)}"
            )
        key = present[0]
        value = self._take(key)
        if not isinstance(value, list):
            raise self._wrong(key, "a list")
        return key, [_Fields(item, self._line_number, f"a {key} condition") for item in value]

    def _take(self, key: str) -> object:
        if key not in self._pending:
            raise MalformedQueryRecordError(
                f"line {self._line_number}: {self._where} lacks the key {key!r}"
            )
        return self._pending.pop(key)

    def _as_texts(self, key: str, value: object) -> tuple[str, ...]:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise self._wrong(key, "a list of text")
        return tuple(str(item) for item in value)

    def _wrong(self, key: str, expected: str) -> MalformedQueryRecordError:
        return MalformedQueryRecordError(
            f"line {self._line_number}: {self._where}.{key} must be {expected}"
        )
