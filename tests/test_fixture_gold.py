"""The gate: gold computed by the code equals gold worked out by hand from the fixture log lines.

`tests/fixtures/expected/gold_facts.json` was derived by reading the thirty-six lines in
`tests/fixtures/corpus/`, not by running anything here; where they disagree the code is wrong until
proven otherwise. See tests/fixtures/README.md for the traps each query is built around.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.no_op_template_miner import NoOpTemplateMiner
from bakeoff.adapters.query_record import read_query_file
from bakeoff.application.corpus_build import CorpusBuildOptions, build_corpus_rungs
from bakeoff.application.ground_truth_validation import (
    GroundTruthScope,
    GroundTruthTargets,
    validate_ground_truth,
)
from bakeoff.domain.bedrock import bedrock_event_ids, bedrock_requirements
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.gold import compute_gold
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery, QueryClass


@pytest.fixture(scope="module")
def facts(fixture_root: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((fixture_root / "expected" / "gold_facts.json").read_text())
    return loaded


@pytest.fixture(scope="module")
def queries(fixture_root: Path) -> tuple[EvaluationQuery, ...]:
    return read_query_file(fixture_root / "queries" / "fixture_queries.jsonl")


@pytest.fixture(scope="module")
def rungs(
    fixture_root: Path,
    protocol: ProtocolConstants,
    queries: tuple[EvaluationQuery, ...],
    facts: dict[str, Any],
) -> dict[int, tuple[NormalizedEvent, ...]]:
    options = replace(
        CorpusBuildOptions.from_protocol(
            protocol, "fixture", tuple(facts["rung_sizes"]), "fixture-manifest"
        ),
        bedrock=bedrock_requirements(queries),
    )
    store = InMemoryEventStore()
    slices = build_corpus_rungs(
        FixtureCorpusLoader(), fixture_root / "corpus", NoOpTemplateMiner(), store, options
    )
    return {corpus_slice.rung_size: tuple(store.read(corpus_slice)) for corpus_slice in slices}


def test_every_query_gold_matches_the_hand_computed_literal_at_every_rung_it_is_used(
    queries: tuple[EvaluationQuery, ...],
    rungs: dict[int, tuple[NormalizedEvent, ...]],
    facts: dict[str, Any],
) -> None:
    assert {query.query_id for query in queries} == set(facts["queries"])
    for query in queries:
        expected = facts["queries"][query.query_id]["gold_event_ids_by_rung"]
        used = sorted(size for size in rungs if size >= query.minimum_rung)
        assert sorted(int(size) for size in expected) == used, query.query_id
        for size in used:
            assert list(compute_gold(query, rungs[size]).event_ids) == expected[str(size)], (
                query.query_id,
                size,
            )


def test_the_null_queries_are_exactly_the_ones_worked_out_by_hand(
    queries: tuple[EvaluationQuery, ...],
    rungs: dict[int, tuple[NormalizedEvent, ...]],
    facts: dict[str, Any],
) -> None:
    for query in queries:
        gold = compute_gold(query, rungs[max(rungs)])
        assert gold.is_null_query is facts["queries"][query.query_id]["is_null"], query.query_id
        assert query.expected.should_abstain is gold.is_null_query, query.query_id


def test_the_chain_groups_into_the_four_labelled_steps_in_order(
    queries: tuple[EvaluationQuery, ...],
    rungs: dict[int, tuple[NormalizedEvent, ...]],
    facts: dict[str, Any],
) -> None:
    chain = next(query for query in queries if query.query_id == "CH-0001")

    steps = [
        [group.group_id, list(group.event_ids)] for group in compute_gold(chain, rungs[36]).groups
    ]

    assert steps == facts["queries"]["CH-0001"]["chain_steps_at_36"]


def test_the_precedent_would_be_the_seed_runs_own_events_were_the_run_not_excluded(
    queries: tuple[EvaluationQuery, ...],
    rungs: dict[int, tuple[NormalizedEvent, ...]],
) -> None:
    """r1 is the only run, so PrecedentExcludesSeedRun is what makes PR-0001 null: its steps do
    exist, in the seed's own run, and without the exclusion they would be the gold set."""
    precedent = next(query for query in queries if query.query_id == "PR-0001")
    assert precedent.seed is not None
    same_run_matches = [
        event.event_id
        for event in rungs[36]
        if event.labels is not None
        and event.labels.run_id == precedent.seed.run_id
        and event.labels.step_label in precedent.seed.step_labels
    ]

    assert same_run_matches == ["auth:21", "auth:22", "process:5"]
    assert compute_gold(precedent, rungs[36]).is_null_query


def test_every_querys_bedrock_is_in_the_rung_it_is_first_used_at(
    queries: tuple[EvaluationQuery, ...],
    rungs: dict[int, tuple[NormalizedEvent, ...]],
) -> None:
    for query in queries:
        held = {event.event_id for event in rungs[query.minimum_rung]}
        assert set(bedrock_event_ids(query)) <= held, query.query_id


def test_the_class_counts_match_the_hand_count(
    queries: tuple[EvaluationQuery, ...], facts: dict[str, Any]
) -> None:
    seeds = Counter(q.query_class.value for q in queries if not q.provenance.is_paraphrase)
    nulls = Counter(
        q.query_class.value
        for q in queries
        if not q.provenance.is_paraphrase and q.expected.should_abstain
    )

    assert dict(seeds) == facts["seed_counts"]
    assert dict(nulls) == facts["null_seed_counts"]
    assert set(seeds) == {query_class.value for query_class in QueryClass}


def test_the_fixture_query_set_passes_every_rule_at_fixture_scale(
    queries: tuple[EvaluationQuery, ...],
    rungs: dict[int, tuple[NormalizedEvent, ...]],
    protocol: ProtocolConstants,
) -> None:
    """The protocol's 150 cases per class cannot be met by ten hand-written queries, so the counts
    are lowered to fixture scale. Every other target is the protocol's own."""
    targets = replace(
        GroundTruthTargets.from_protocol(protocol),
        minimum_cases_per_class=1,
        minimum_null_cases_per_class=1,
        minimum_answerable_malicious_cases_per_class=0,
    )
    scope = GroundTruthScope("fixture", frozenset({"fixture"}), rungs)

    report = validate_ground_truth(queries, scope, targets)

    assert report.violations == ()
    assert report.validated_query_count == 10
