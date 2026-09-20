"""The ground-truth JSONL is a wire format: abbreviated keys on disk, domain names in memory, and
the edge mapper is the one place the two meet (ARCHITECTURE.md sections 5 and 11)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bakeoff.adapters.query_record import (
    parse_query_record,
    read_query_file,
    to_evaluation_query,
)
from bakeoff.domain.errors import MalformedQueryRecordError
from bakeoff.domain.queries import (
    ComparisonOperator,
    EvaluationQuery,
    PredicateCombinator,
    QueryClass,
)
from bakeoff.domain.verdicts import VerdictClassification

POINT_LOOKUP = {
    "query_id": "PL-0001",
    "class": "POINT_LOOKUP",
    "corpus": "fixture",
    "min_rung": 12,
    "text": "Which accounts failed from 203.0.113.44?",
    "anchor": {"event_id": "auth:19", "ts": "2026-03-01T09:47:02Z"},
    "predicate": {
        "all": [
            {"field": "src_ip", "op": "eq", "value": "203.0.113.44"},
            {"field": "user", "op": "in", "value": ["admin", "root"]},
            {
                "field": "ts",
                "op": "between",
                "value": ["2026-03-01T09:47:02Z", "2026-03-01T09:47:04Z"],
            },
        ]
    },
    "seed": None,
    "expected": {"classification": "malicious", "answer_set": ["admin", "root"], "abstain": False},
    "hard_negative_ids": ["auth:1", "auth:3", "auth:5"],
    "provenance": {"author": "human", "paraphrase_of": None, "second_annotator": None},
}
CHAIN = {
    **POINT_LOOKUP,
    "query_id": "CH-0001",
    "class": "CHAIN",
    "predicate": None,
    "seed": {
        "event_ids": ["auth:19", "auth:21"],
        "step_labels": ["T1110.001", "T1078"],
        "run_id": "r1",
    },
    "provenance": {"author": "human", "paraphrase_of": "CH-0000", "second_annotator": "second"},
}


def line_of(record: dict[str, object]) -> str:
    return json.dumps(record)


def convert(record: dict[str, object]) -> EvaluationQuery:
    return to_evaluation_query(parse_query_record(1, line_of(record)))


def test_the_wire_keys_become_domain_names_at_the_edge() -> None:
    query = convert(POINT_LOOKUP)

    assert query.query_id == "PL-0001"
    assert query.query_class is QueryClass.POINT_LOOKUP
    assert query.corpus_id == "fixture"
    assert query.minimum_rung == 12
    assert query.anchor.event_id == "auth:19"
    assert query.anchor.timestamp_utc == datetime(2026, 3, 1, 9, 47, 2, tzinfo=UTC)
    assert query.expected.classification is VerdictClassification.MALICIOUS
    assert query.expected.answer_set == ("admin", "root")
    assert query.expected.should_abstain is False
    assert query.hard_negative_ids == ("auth:1", "auth:3", "auth:5")
    assert query.provenance.author == "human"
    assert query.provenance.paraphrase_of is None


def test_predicate_field_names_use_the_domain_spelling_after_mapping() -> None:
    predicate = convert(POINT_LOOKUP).predicate

    assert predicate is not None
    assert predicate.combinator is PredicateCombinator.ALL
    assert [condition.field_name for condition in predicate.conditions] == [
        "source_ip",
        "user_name",
        "timestamp_utc",
    ]
    assert [condition.operator for condition in predicate.conditions] == [
        ComparisonOperator.EQUALS,
        ComparisonOperator.IS_ONE_OF,
        ComparisonOperator.BETWEEN,
    ]
    assert predicate.conditions[0].values == ("203.0.113.44",)
    assert predicate.conditions[1].values == ("admin", "root")


def test_an_any_predicate_maps_to_the_any_combinator() -> None:
    record = {**POINT_LOOKUP, "predicate": {"any": [{"field": "host", "op": "ne", "value": "x"}]}}

    predicate = convert(record).predicate

    assert predicate is not None
    assert predicate.combinator is PredicateCombinator.ANY
    assert predicate.conditions[0].field_name == "host_name"


def test_a_seed_maps_with_its_run_and_steps() -> None:
    query = convert(CHAIN)

    assert query.query_class is QueryClass.CHAIN
    assert query.predicate is None
    assert query.seed is not None
    assert query.seed.run_id == "r1"
    assert query.seed.event_ids == ("auth:19", "auth:21")
    assert query.seed.step_labels == ("T1110.001", "T1078")
    assert query.provenance.paraphrase_of == "CH-0000"
    assert query.provenance.second_annotator == "second"
    assert query.cluster_id == "CH-0000"


def test_the_authored_fixture_queries_all_load(fixture_root: Path) -> None:
    queries = read_query_file(fixture_root / "queries" / "fixture_queries.jsonl")

    assert [query.query_id for query in queries] == [
        "PL-0001", "PL-0002", "PL-0003", "PL-0004", "PL-0005",
        "PR-0001", "PR-0002", "CH-0001", "CH-0002", "CH-0003",
    ]  # fmt: skip


def test_blank_lines_are_skipped_and_line_numbers_count_them(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text(f"\n{line_of(POINT_LOOKUP)}\n\n{{broken\n")

    with pytest.raises(MalformedQueryRecordError, match="line 4"):
        read_query_file(path)


@pytest.mark.parametrize(
    ("record", "fragment"),
    [
        ({**POINT_LOOKUP, "class": "LOOKUP"}, "LOOKUP"),
        ({**POINT_LOOKUP, "min_rung": "12"}, "min_rung"),
        ({**POINT_LOOKUP, "hard_negative_id": []}, "hard_negative_id"),
        ({**POINT_LOOKUP, "anchor": {"event_id": "a", "ts": "2026-03-01T09:47:02"}}, "zone"),
        ({**POINT_LOOKUP, "anchor": {"event_id": "a", "ts": "yesterday"}}, "yesterday"),
        ({**POINT_LOOKUP, "predicate": None}, "predicate"),
        ({**POINT_LOOKUP, "predicate": {"all": [], "any": []}}, "exactly one"),
        ({**POINT_LOOKUP, "predicate": {"all": []}}, "at least one"),
        (
            {
                **POINT_LOOKUP,
                "predicate": {"all": [{"field": "source_ip", "op": "eq", "value": "x"}]},
            },
            "source_ip",
        ),
        (
            {
                **POINT_LOOKUP,
                "predicate": {"all": [{"field": "src_ip", "op": "like", "value": "x"}]},
            },
            "like",
        ),
        (
            {
                **POINT_LOOKUP,
                "predicate": {"all": [{"field": "ts", "op": "between", "value": "x"}]},
            },
            "list",
        ),
        (
            {
                **POINT_LOOKUP,
                "predicate": {"all": [{"field": "src_ip", "op": "eq", "value": ["x"]}]},
            },
            "text",
        ),
        ({**CHAIN, "seed": None}, "seed"),
        (
            {
                **POINT_LOOKUP,
                "expected": {"classification": "evil", "answer_set": [], "abstain": False},
            },
            "evil",
        ),
        (
            {
                **POINT_LOOKUP,
                "expected": {"classification": "benign", "answer_set": [], "abstain": "no"},
            },
            "abstain",
        ),
    ],
)
def test_a_malformed_record_is_refused_by_name_with_its_line(
    record: dict[str, object], fragment: str
) -> None:
    with pytest.raises(MalformedQueryRecordError, match=fragment) as refused:
        convert(record)

    assert "line 1" in str(refused.value)


def test_text_that_is_not_json_is_refused() -> None:
    with pytest.raises(MalformedQueryRecordError, match="line 7"):
        parse_query_record(7, "not json")


def test_a_record_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(MalformedQueryRecordError, match="object"):
        parse_query_record(1, "[1, 2]")
