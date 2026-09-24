"""C0, the oracle: gold evidence handed straight through.

It is the ceiling rather than a competitor. Every mode-E number an arm reaches is read against
what the same generator produced when the retrieval step could not have gone wrong, so the one
thing this control must never do is be clever: it reads gold, and nothing else about it is a
retrieval decision.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.oracle_arm import ORACLE_ARM_ID, OracleArm
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.application.ports import LexicalIndex, VectorIndex
from bakeoff.domain.errors import IndexBuildError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import QueryClass, SeedIncident
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import equals_predicate, make_query

# alice is on e1 and e3. r1 is the seed run, spanning two steps; r2 repeats T1 an hour later,
# which is the precedent, and e5 belongs to neither run.
EVENTS = (
    make_event("e1", "09:00:00", user="alice", run_id="r1", step_label="T1"),
    make_event("e2", "09:01:00", user="bob", run_id="r1", step_label="T2"),
    make_event("e3", "09:02:00", user="alice"),
    make_event("e4", "10:00:00", user="carol", run_id="r2", step_label="T1"),
    make_event("e5", "10:05:00", user="dave"),
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=5
)


def no_index(_options: Mapping[str, ProtocolValue]) -> LexicalIndex:
    raise AssertionError("the oracle builds no index; it is handed the answer")


def no_vector_index(_options: Mapping[str, ProtocolValue]) -> VectorIndex:
    raise AssertionError("the oracle builds no index; it is handed the answer")


def dependencies_of(
    protocol: ProtocolConstants, events: tuple[NormalizedEvent, ...] = EVENTS
) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, events)
    return ArmDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_lexical_index=no_index,
        new_vector_index=no_vector_index,
        new_embedding_model=FakeEmbeddingModel,
        new_reranker=FakeReranker,
        new_token_counter=FakeTokenCounter,
    )


def indexed_oracle(protocol: ProtocolConstants) -> OracleArm:
    arm = OracleArm(dependencies_of(protocol), {})
    arm.index(SLICE)
    return arm


def test_the_oracle_is_registered() -> None:
    assert is_registered(ORACLE_ARM_ID)


def test_a_point_lookup_retrieves_exactly_what_the_predicate_matches(
    protocol: ProtocolConstants,
) -> None:
    arm = indexed_oracle(protocol)
    query = make_query("q1", predicate=equals_predicate("user_name", "alice"))

    result = arm.retrieve(query, depth=10)

    assert result.ranked_event_ids == ("e1", "e3")


def test_a_precedent_retrieves_the_other_run_and_never_the_seed_run(
    protocol: ProtocolConstants,
) -> None:
    """The oracle inherits gold's own exclusion; restating it here would be a second definition."""
    arm = indexed_oracle(protocol)
    query = make_query(
        "q2",
        QueryClass.PRECEDENT,
        seed=SeedIncident(run_id="r1", event_ids=("e1",), step_labels=("T1",)),
    )

    result = arm.retrieve(query, depth=10)

    assert result.ranked_event_ids == ("e4",)


def test_a_chain_retrieves_the_seed_run_in_time_order(protocol: ProtocolConstants) -> None:
    arm = indexed_oracle(protocol)
    query = make_query(
        "q3",
        QueryClass.CHAIN,
        seed=SeedIncident(run_id="r1", event_ids=("e1",), step_labels=("T1", "T2")),
    )

    result = arm.retrieve(query, depth=10)

    assert result.ranked_event_ids == ("e1", "e2")


def test_a_chain_cut_at_depth_reaches_every_step_before_a_second_event_of_any(
    protocol: ProtocolConstants,
) -> None:
    """The ceiling for step recall at every depth. Cut in time order, a long first step filled
    the whole list: on AIT-LDS the oracle's step recall at 10 was 0.125 (one step of eight), below
    BM25 and the time-proximity baseline (run-20260924T040239Z)."""
    long_first_step = (
        make_event("s1", "09:00:00", run_id="r1", step_label="T1"),
        make_event("s2", "09:00:01", run_id="r1", step_label="T1"),
        make_event("s3", "09:00:02", run_id="r1", step_label="T1"),
        make_event("s4", "09:05:00", run_id="r1", step_label="T2"),
        make_event("s5", "09:09:00", run_id="r1", step_label="T3"),
    )
    arm = OracleArm(dependencies_of(protocol, long_first_step), {})
    arm.index(SLICE)
    query = make_query(
        "q7",
        QueryClass.CHAIN,
        seed=SeedIncident(run_id="r1", event_ids=("s1",), step_labels=("T1", "T2", "T3")),
    )

    assert arm.retrieve(query, depth=3).ranked_event_ids == ("s1", "s4", "s5")
    assert arm.retrieve(query, depth=10).ranked_event_ids == ("s1", "s4", "s5", "s2", "s3")


def test_a_null_query_retrieves_nothing(protocol: ProtocolConstants) -> None:
    """An empty gold set is the right answer, not a failure: the oracle hands back nothing and
    the generator is measured on whether it abstains."""
    arm = indexed_oracle(protocol)
    query = make_query("q4", predicate=equals_predicate("user_name", "nobody"))

    assert arm.retrieve(query, depth=10).evidence == ()


def test_gold_larger_than_the_depth_is_cut_rather_than_reported_whole(
    protocol: ProtocolConstants,
) -> None:
    """The ceiling is read at the same depth as the arms it is a ceiling for. Handing back more
    than depth would compare an arm's top ten against an oracle's top fifty."""
    arm = indexed_oracle(protocol)
    query = make_query("q5", predicate=equals_predicate("user_name", "alice"))

    assert arm.retrieve(query, depth=1).ranked_event_ids == ("e1",)


def test_every_gold_event_carries_the_same_score(protocol: ProtocolConstants) -> None:
    """Gold is a set. Scoring one member above another would invent a ranking signal that the
    ground truth does not contain, and the oracle would stop being the ceiling for nDCG."""
    arm = indexed_oracle(protocol)
    query = make_query("q6", predicate=equals_predicate("user_name", "alice"))

    scores = {evidence.score for evidence in arm.retrieve(query, depth=10).evidence}

    assert scores == {1.0}


def test_the_evidence_carries_the_rendered_event(protocol: ProtocolConstants) -> None:
    """A generator reads the same text from the oracle as from any other arm, or the oracle gap
    would measure two renderings rather than two retrievals."""
    arm = indexed_oracle(protocol)
    query = make_query("q7", predicate=equals_predicate("user_name", "alice"))

    assert "alice" in arm.retrieve(query, depth=10).evidence[0].rendered_text


def test_retrieving_before_indexing_is_refused(protocol: ProtocolConstants) -> None:
    """Gold is computed against the rung, so an un-indexed oracle would compute it against no
    events and report a null query for every question asked of it."""
    arm = OracleArm(dependencies_of(protocol), {})

    with pytest.raises(IndexBuildError):
        arm.retrieve(make_query("q8"), depth=10)
