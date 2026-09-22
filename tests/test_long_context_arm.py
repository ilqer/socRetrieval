"""A0: the whole rung as evidence, or a template table when the whole rung does not fit.

The arm retrieves nothing — that is its definition, and most of what is checked here is that it
does not quietly become an arm that does. The counts come from `FakeTokenCounter`, which is not a
tokeniser: these tests fix what A0 does with a count, never what any real count is.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.long_context_arm import LONG_CONTEXT_ARM_ID, LongContextArm
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.application.ports import LexicalIndex, VectorIndex
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import QueryClass
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import equals_predicate, make_query

# Three events on template t1 and one on t2, so the fallback table has two rows in a known order.
EVENTS = (
    make_event("e1", "09:00:00", user="alice", message="login failed", template_id="t1"),
    make_event("e2", "09:01:00", user="bob", message="login failed", template_id="t1"),
    make_event("e3", "09:02:00", user="carol", message="disk full", template_id="t2"),
    make_event("e4", "09:03:00", user="dave", message="login failed", template_id="t1"),
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=4
)
UNMINED_SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=24, subsample_seed=1, manifest_hash="abc", event_count=4
)

# The window a rung of four rendered events fits inside, and one it does not.
ROOMY = {"context_window_tokens": 100_000, "prompt_overhead_tokens": 500}
CRAMPED = {"context_window_tokens": 4_010, "prompt_overhead_tokens": 5}


def no_index(_options: Mapping[str, ProtocolValue]) -> LexicalIndex:
    raise AssertionError("A0 builds no index; the model is the index")


def no_vector_index(_options: Mapping[str, ProtocolValue]) -> VectorIndex:
    raise AssertionError("A0 builds no index; the model is the index")


def dependencies_of(
    protocol: ProtocolConstants, events: tuple[NormalizedEvent, ...] = EVENTS
) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, events)
    return dependencies_with(protocol, store)


def dependencies_with(protocol: ProtocolConstants, store: InMemoryEventStore) -> ArmDependencies:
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


def indexed_arm(
    protocol: ProtocolConstants,
    options: Mapping[str, ProtocolValue] | None = None,
    events: tuple[NormalizedEvent, ...] = EVENTS,
) -> LongContextArm:
    arm = LongContextArm(dependencies_of(protocol, events), dict(options or ROOMY))
    arm.index(SLICE)
    return arm


def test_the_long_context_arm_is_registered() -> None:
    assert is_registered(LONG_CONTEXT_ARM_ID)


def test_a_rung_inside_the_window_is_handed_over_whole(protocol: ProtocolConstants) -> None:
    arm = indexed_arm(protocol)

    result = arm.retrieve(make_query("q1"), depth=2)

    assert result.ranked_event_ids == ("e1", "e2", "e3", "e4")


def test_the_depth_is_not_a_cut_on_this_arm(protocol: ProtocolConstants) -> None:
    """`evidence.ranked_list_depth_mode_r` is frozen at 100 for every arm except A0, A5 and A6.
    Cutting A0 to a top k would make it a retrieval arm with a very bad ranking function."""
    arm = indexed_arm(protocol)

    assert len(arm.retrieve(make_query("q1"), depth=1).evidence) == len(EVENTS)


def test_the_rung_is_handed_over_in_time_order(protocol: ProtocolConstants) -> None:
    """`evidence.ordering` is frozen chronological, and order carries causality in a chain."""
    shuffled = (EVENTS[2], EVENTS[0], EVENTS[3], EVENTS[1])
    arm = indexed_arm(protocol, events=shuffled)

    assert arm.retrieve(make_query("q1"), depth=100).ranked_event_ids == ("e1", "e2", "e3", "e4")


def test_the_query_changes_nothing_about_what_is_handed_over(protocol: ProtocolConstants) -> None:
    """A0 does not read the question. Whatever selection happens, happens inside the model, which
    is the whole thing the arm exists to measure."""
    arm = indexed_arm(protocol)

    asked = arm.retrieve(make_query("q1", predicate=equals_predicate("user_name", "alice")), 100)
    asked_otherwise = arm.retrieve(make_query("q2", QueryClass.CHAIN), 100)

    assert asked.ranked_event_ids == asked_otherwise.ranked_event_ids


def test_the_token_count_and_what_it_was_compared_against_are_both_reported(
    protocol: ProtocolConstants,
) -> None:
    """The protocol asks for the count to be logged, so the arm exposes it rather than deciding
    quietly: 100000 window less 500 prompt less 4000 reserved output leaves 95500."""
    arm = indexed_arm(protocol)

    assert arm.decision.budget_tokens == 95_500
    assert arm.decision.corpus_tokens > 0
    assert arm.decision.is_eligible


def test_a_rung_over_the_window_falls_back_to_the_template_table(
    protocol: ProtocolConstants,
) -> None:
    """Two rows, the commonest template first, each standing for its earliest event."""
    arm = indexed_arm(protocol, CRAMPED)

    result = arm.retrieve(make_query("q1"), depth=100)

    assert not arm.decision.is_eligible
    assert result.ranked_event_ids == ("e1", "e3")


def test_a_fallback_row_says_how_many_events_it_stands_for(protocol: ProtocolConstants) -> None:
    arm = indexed_arm(protocol, CRAMPED)

    result = arm.retrieve(make_query("q1"), depth=100)

    assert result.evidence[0].rendered_text.startswith("[3x] ")
    assert result.evidence[1].rendered_text.startswith("[1x] ")


def test_a_fallback_row_scores_the_share_of_the_rung_it_covers(
    protocol: ProtocolConstants,
) -> None:
    arm = indexed_arm(protocol, CRAMPED)

    result = arm.retrieve(make_query("q1"), depth=100)

    assert result.evidence[0].score == pytest.approx(0.75)
    assert result.evidence[1].score == pytest.approx(0.25)


def test_the_overflow_is_reported_rather_than_just_the_refusal(
    protocol: ProtocolConstants,
) -> None:
    arm = indexed_arm(protocol, CRAMPED)

    assert arm.decision.overflow_tokens > 0


def test_a_window_nobody_named_is_refused(protocol: ProtocolConstants) -> None:
    """Exactly C2's rule for its alert sources: a guessed window would report A0 as having run
    long context on a rung that may never have fitted."""
    arm = LongContextArm(dependencies_of(protocol), {"prompt_overhead_tokens": 500})

    with pytest.raises(InvalidConfigurationError, match="context_window_tokens"):
        arm.index(SLICE)


def test_a_prompt_overhead_nobody_named_is_refused(protocol: ProtocolConstants) -> None:
    """The prompt is half of `corpus_plus_prompt_within_model_window`. Leaving it out implements
    a different rule, and one that over-reports what fits."""
    arm = LongContextArm(dependencies_of(protocol), {"context_window_tokens": 100_000})

    with pytest.raises(InvalidConfigurationError, match="prompt_overhead_tokens"):
        arm.index(SLICE)


def test_the_table_is_measured_against_the_same_budget_rather_than_assumed_to_fit(
    protocol: ProtocolConstants,
) -> None:
    """A compacted rung can still overflow. Cutting rows to make it fit would drop the rarest
    templates first, and a rare template is what an attack usually looks like."""
    arm = indexed_arm(protocol, CRAMPED)

    fallback = arm.fallback_decision

    assert fallback is not None
    assert fallback.budget_tokens == arm.decision.budget_tokens
    assert fallback.corpus_tokens < arm.decision.corpus_tokens


def test_a_rung_that_fitted_has_no_fallback_to_report(protocol: ProtocolConstants) -> None:
    assert indexed_arm(protocol).fallback_decision is None


def test_an_unmined_rung_that_overflows_is_refused_rather_than_truncated(
    protocol: ProtocolConstants,
) -> None:
    """With no templates there is no table, and sending the first events that happen to fit would
    report long context on a corpus the model never saw."""
    unmined = tuple(make_event(f"u{index}", "09:00:0" + str(index)) for index in range(4))

    with pytest.raises(InvalidConfigurationError):
        indexed_arm(protocol, CRAMPED, events=unmined)


def test_retrieving_before_indexing_is_refused(protocol: ProtocolConstants) -> None:
    arm = LongContextArm(dependencies_of(protocol), dict(ROOMY))

    with pytest.raises(IndexBuildError):
        arm.retrieve(make_query("q1"), depth=100)


def test_an_evidence_order_this_arm_cannot_produce_is_refused(
    protocol: ProtocolConstants,
) -> None:
    """A0 ranks nothing, so it has no similarity order to put evidence in. Honouring the sweep's
    other setting by quietly using the clock would report one ordering while running another."""
    arm = LongContextArm(
        dependencies_of(protocol), ROOMY | {"evidence_ordering": "similarity_order"}
    )

    with pytest.raises(InvalidConfigurationError, match="similarity_order"):
        arm.index(SLICE)


def test_the_window_is_part_of_what_stamped_the_list(protocol: ProtocolConstants) -> None:
    """The same rung under two windows is long context in one and a template table in the other,
    so a stamp that did not move would say two different lists came from one configuration."""
    roomy = indexed_arm(protocol).retrieve(make_query("q1"), depth=100)
    cramped = indexed_arm(protocol, CRAMPED).retrieve(make_query("q1"), depth=100)

    assert roomy.config_hash != cramped.config_hash


def test_a_refused_rung_leaves_no_evidence_from_the_one_before_it(
    protocol: ProtocolConstants,
) -> None:
    """Otherwise the previous rung's events would stand beside this rung's token count, and the
    pair would be reported as one measurement."""
    unmined = tuple(make_event(f"u{index}", "09:00:0" + str(index)) for index in range(4))
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    store.write(UNMINED_SLICE, unmined)
    arm = LongContextArm(dependencies_with(protocol, store), dict(CRAMPED))

    arm.index(SLICE)
    assert arm.retrieve(make_query("q1"), depth=100).evidence

    with pytest.raises(InvalidConfigurationError):
        arm.index(UNMINED_SLICE)

    with pytest.raises(IndexBuildError):
        arm.retrieve(make_query("q1"), depth=100)
