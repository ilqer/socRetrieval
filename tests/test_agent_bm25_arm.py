"""A6: an agent searching the lexical index, driven by a scripted model over a hand-built rung.

e1 vpn login bpotter      e2 dns query long label      e3 vpn logout bpotter      e4 web get
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.adapters.agent_bm25_arm import ARM_ID, SEARCH_TOOL, AgentBm25Arm
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.domain.agents import FINISH_TOOL, ToolCall
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants
from event_builders import make_event
from fake_agent_model import FakeAgentModel
from fake_embedding_model import FakeEmbeddingModel
from fake_lexical_index import FakeLexicalIndex
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import make_query

EVENTS = (
    make_event("e1", "09:00:00", message="vpn login bpotter"),
    make_event("e2", "09:01:00", message="dns query long label"),
    make_event("e3", "09:02:00", message="vpn logout bpotter"),
    make_event("e4", "09:03:00", message="web get"),
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=4
)
QUERY = replace(make_query("PL-1"), text="when did bpotter use the vpn")


def indexed_arm(protocol: ProtocolConstants, agent: FakeAgentModel) -> AgentBm25Arm:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    arm = AgentBm25Arm(
        ArmDependencies(
            protocol=protocol,
            event_store=store,
            clock=SystemClock(),
            new_lexical_index=FakeLexicalIndex,
            new_vector_index=lambda _options: (_ for _ in ()).throw(AssertionError("no vectors")),
            new_embedding_model=FakeEmbeddingModel,
            new_reranker=FakeReranker,
            new_token_counter=FakeTokenCounter,
            new_agent_model=agent,
        ),
        {},
    )
    arm.index(SLICE)
    return arm


def search(text: str) -> ToolCall:
    return ToolCall(SEARCH_TOOL, {"query": text})


def finish(event_ids: str) -> ToolCall:
    return ToolCall(FINISH_TOOL, {"event_ids": event_ids})


def test_the_agent_is_registered() -> None:
    assert is_registered(ARM_ID)


def test_the_first_call_is_forced_to_search_the_raw_question(protocol: ProtocolConstants) -> None:
    agent = FakeAgentModel([finish("e1")])

    indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    (first_turn,) = agent.transcripts[0].turns
    assert first_turn.call == search("when did bpotter use the vpn")
    assert "[e1] " in first_turn.tool_output
    assert "[e3] " in first_turn.tool_output
    assert "[e4] " not in first_turn.tool_output


def test_finish_hands_over_the_events_it_names_in_its_order(protocol: ProtocolConstants) -> None:
    agent = FakeAgentModel([search("dns label"), finish("e2, e3 e1")])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    assert result.ranked_event_ids == ("e2", "e3", "e1")


def test_an_event_the_agent_was_never_shown_is_not_retrieved(protocol: ProtocolConstants) -> None:
    agent = FakeAgentModel([finish("e1, e4")])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    assert result.ranked_event_ids == ("e1",)


def test_an_agent_that_spends_its_budget_hands_over_everything_it_saw(
    protocol: ProtocolConstants,
) -> None:
    budget = protocol.require_mapping("arms.a6_agent")["call_budget"]
    agent = FakeAgentModel([search("dns"), *[search("web")] * 200])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert len(arm.turns_by_query_id["PL-1"]) == budget
    assert set(result.ranked_event_ids) == {"e1", "e2", "e3", "e4"}


def test_an_unknown_tool_is_answered_with_the_tools_and_spends_a_call(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([ToolCall("read_file", {"path": "/etc/passwd"}), finish("e1")])
    arm = indexed_arm(protocol, agent)

    arm.retrieve(QUERY, depth=10)

    answered = arm.turns_by_query_id["PL-1"][1].tool_output
    assert "No tool 'read_file'" in answered
    assert SEARCH_TOOL in answered


def test_an_arm_built_without_an_agent_model_is_refused(protocol: ProtocolConstants) -> None:
    store = InMemoryEventStore()
    with pytest.raises(InvalidConfigurationError, match="agent model"):
        AgentBm25Arm(
            ArmDependencies(
                protocol=protocol,
                event_store=store,
                clock=SystemClock(),
                new_lexical_index=FakeLexicalIndex,
                new_vector_index=lambda _options: (_ for _ in ()).throw(AssertionError()),
                new_embedding_model=FakeEmbeddingModel,
                new_reranker=FakeReranker,
                new_token_counter=FakeTokenCounter,
            ),
            {},
        )
