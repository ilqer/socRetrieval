"""C3, the two shortcut baselines that produce a ranked list.

Each one has to be good at its own shortcut and blind to everything else: that is what makes a
class it solves a finding about the ground truth rather than a bug in the baseline.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.shortcut_arms import (
    SAME_ENTITY_ARM_ID,
    TIME_PROXIMITY_ARM_ID,
    SameEntityArm,
    TimeProximityArm,
)
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.application.ports import LexicalIndex, VectorIndex
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import make_query

# e3 is the anchor. e2 and e4 sit a minute either side of it; e1 and e5 are five minutes out.
# alice is on the anchor and on e5, which is the furthest event in time.
EVENTS = (
    make_event("e1", "08:57:00", host="intranet", user="bob"),
    make_event("e2", "09:01:00", host="other", user="carol"),
    make_event("e3", "09:02:00", host="intranet", user="alice"),
    make_event("e4", "09:03:00", host="other", user="dave"),
    make_event("e5", "09:07:00", host="intranet", user="alice"),
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=5
)


def no_index(_options: Mapping[str, ProtocolValue]) -> LexicalIndex:
    raise AssertionError("a shortcut baseline builds no index; that is the whole point of it")


def no_vector_index(_options: Mapping[str, ProtocolValue]) -> VectorIndex:
    raise AssertionError("a shortcut baseline builds no index; that is the whole point of it")


def dependencies_of(protocol: ProtocolConstants) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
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


def anchored_on(event_id: str, clock: str) -> EvaluationQuery:
    query = make_query("q1", corpus_id="fixture", minimum_rung=12, anchor_clock=clock)
    return replace(query, anchor=replace(query.anchor, event_id=event_id))


def test_both_shortcut_baselines_are_registered() -> None:
    assert is_registered(TIME_PROXIMITY_ARM_ID)
    assert is_registered(SAME_ENTITY_ARM_ID)


def test_time_proximity_ranks_outwards_from_the_anchor(protocol: ProtocolConstants) -> None:
    arm = TimeProximityArm(TIME_PROXIMITY_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(anchored_on("e3", "09:02:00"), depth=5)

    # 0s, then 60s, then 60s, then 300s, then 300s; ties break by identifier.
    assert result.ranked_event_ids == ("e3", "e2", "e4", "e1", "e5")


def test_time_proximity_reads_nothing_but_the_clock(protocol: ProtocolConstants) -> None:
    """Moving the anchor without touching the corpus must reorder the whole list."""
    arm = TimeProximityArm(TIME_PROXIMITY_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    late = arm.retrieve(anchored_on("e3", "09:07:00"), depth=2)

    assert late.ranked_event_ids == ("e5", "e4")


def test_same_entity_puts_the_events_sharing_most_with_the_anchor_first(
    protocol: ProtocolConstants,
) -> None:
    arm = SameEntityArm(SAME_ENTITY_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(anchored_on("e3", "09:02:00"), depth=5)

    # e3 and e5 share host and user; e1 shares the host alone. e2 and e4 share neither and are
    # not candidates at all.
    assert result.ranked_event_ids == ("e3", "e5", "e1")


def test_same_entity_leaves_out_everything_that_shares_nothing(
    protocol: ProtocolConstants,
) -> None:
    # Padding the list with the rest of the rung would let a gold event count as found on no
    # signal whatever, and the baseline would flag classes it never actually solved.
    arm = SameEntityArm(SAME_ENTITY_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(anchored_on("e3", "09:02:00"), depth=5)

    assert "e2" not in result.ranked_event_ids
    assert "e4" not in result.ranked_event_ids


def test_same_entity_retrieves_nothing_when_the_anchor_is_not_in_the_rung(
    protocol: ProtocolConstants,
) -> None:
    """Below its minimum rung a query's anchor may be absent; inventing a ranking would be worse."""
    arm = SameEntityArm(SAME_ENTITY_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    assert arm.retrieve(anchored_on("e99", "09:02:00"), depth=5).evidence == ()


def test_a_shortcut_baseline_scores_are_comparable_inside_the_arm(
    protocol: ProtocolConstants,
) -> None:
    arm = TimeProximityArm(TIME_PROXIMITY_ARM_ID, dependencies_of(protocol), {})
    arm.index(SLICE)

    result = arm.retrieve(anchored_on("e3", "09:02:00"), depth=5)

    assert result.evidence[0].score == pytest.approx(1.0)
    assert result.evidence[0].score > result.evidence[-1].score
