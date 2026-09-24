"""A6: an agent searching the lexical index, driven by a scripted model over a hand-built rung.

e1 vpn login bpotter      e2 dns query long label      e3 vpn logout bpotter      e4 web get

The forced first search, "when did bpotter use the vpn", finds e1 and e3 (two words each, tied,
so in id order); "dns" finds e2 and "web" finds e4. The fake tokeniser counts words.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.agent_bm25_arm import ARM_ID, SEARCH_TOOL, TOOLS, AgentBm25Arm
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.domain.agents import (
    AGENT_PROMPT_ID,
    FINISH_TOOL,
    UNREADABLE_CALL,
    AgentLoopLog,
    LoopStop,
    ModelCost,
    ToolCall,
    ToolSpecification,
    count_conversation_tokens,
)
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.rendering import RenderProfile, render_event
from bakeoff.domain.retrieval import RetrievalResult
from event_builders import make_event
from fake_agent_model import COST_PER_CALL, FakeAgentModel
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
OPTIONS: Mapping[str, ProtocolValue] = {
    "agent_model": "fake-agent",
    "agent_prompt": AGENT_PROMPT_ID,
    "context_window_tokens": 32768,
    "generator_model": "fake-word-tokeniser",
}


def dependencies_with(protocol: ProtocolConstants, agent: FakeAgentModel) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return ArmDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_lexical_index=FakeLexicalIndex,
        new_vector_index=lambda _options: (_ for _ in ()).throw(AssertionError("no vectors")),
        new_embedding_model=FakeEmbeddingModel,
        new_reranker=FakeReranker,
        new_token_counter=FakeTokenCounter,
        new_agent_model=agent,
    )


def indexed_arm(
    protocol: ProtocolConstants,
    agent: FakeAgentModel,
    options: Mapping[str, ProtocolValue] = OPTIONS,
) -> AgentBm25Arm:
    arm = AgentBm25Arm(dependencies_with(protocol, agent), options)
    arm.index(SLICE)
    return arm


def protocol_with(
    protocol: ProtocolConstants, path: str, value: ProtocolValue
) -> ProtocolConstants:
    entry = protocol.require_entry(path)
    return replace(protocol, entries=dict(protocol.entries) | {path: replace(entry, value=value)})


def window_leaving(protocol: ProtocolConstants, conversation_tokens: int) -> int:
    """The window whose room for the conversation, once the reply is reserved, is exactly this."""
    return conversation_tokens + protocol.require_integer("generator.max_output_tokens")


def loop_log(result: RetrievalResult) -> AgentLoopLog:
    """What the loop did, which A6 hands back with every retrieval."""
    assert result.agent_loop_log is not None
    return result.agent_loop_log


def search(text: str) -> ToolCall:
    return ToolCall(SEARCH_TOOL, {"query": text})


def finish(event_ids: str) -> ToolCall:
    return ToolCall(FINISH_TOOL, {"event_ids": event_ids})


def test_the_agent_is_registered() -> None:
    assert is_registered(ARM_ID)


def test_the_tools_are_worded_as_agent_prompt_v1() -> None:
    """A wording change fails here: it is a new AGENT_PROMPT_ID, and a new plan with it."""
    assert AGENT_PROMPT_ID == "agent-prompt-v1"
    assert (
        ToolSpecification(
            SEARCH_TOOL,
            "Search the logs with BM25 and return the best-matching events.",
            {"query": "the words to search for"},
        ),
        ToolSpecification(
            FINISH_TOOL,
            "End the search and hand over what answers the question.",
            {"event_ids": "the ids of the events that answer the question, comma-separated"},
        ),
    ) == TOOLS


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


def test_finish_is_not_cut_to_depth_because_the_agent_chose_it(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([search("dns label"), finish("e2, e3 e1")])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=1)

    assert result.ranked_event_ids == ("e2", "e3", "e1")


def test_finish_ids_written_as_the_search_shows_them_are_still_retrieved(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([finish("[e3], [e1]")])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert result.ranked_event_ids == ("e3", "e1")
    assert loop_log(result).refused_event_ids == ()


def test_an_event_the_agent_was_never_shown_is_not_retrieved_and_is_refused_by_name(
    protocol: ProtocolConstants,
) -> None:
    # The forced search showed e1 and e3; e4 exists but was never shown, e9 does not exist.
    agent = FakeAgentModel([finish("e1, e4, e9")])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert result.ranked_event_ids == ("e1",)
    assert loop_log(result).refused_event_ids == ("e4", "e9")


def test_an_agent_that_spends_its_budget_hands_over_what_it_saw_cut_to_depth(
    protocol: ProtocolConstants,
) -> None:
    budget = protocol.require_mapping("arms.a6_agent")["call_budget"]
    agent = FakeAgentModel([search("dns"), *[search("web")] * 200])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=3)

    log = loop_log(result)
    assert len(log.calls) == budget
    # Seen in the order e1, e3 (the forced search), e2 (dns), e4 (web); the first three are kept.
    assert result.ranked_event_ids == ("e1", "e3", "e2")
    assert log.stopped_because is LoopStop.CALL_BUDGET_SPENT
    assert log.refused_event_ids == ()


def test_the_log_keeps_every_call_what_it_returned_and_what_asking_for_it_cost(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([search("dns label"), finish("e2, e1")])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    log = loop_log(result)
    forced, searched, finished = log.calls
    # The forced first search asked no model; the agent's own two calls each cost one call.
    assert (forced.call, forced.cost) == (search("when did bpotter use the vpn"), None)
    assert (searched.call, searched.cost) == (search("dns label"), COST_PER_CALL)
    assert searched.tool_output is not None
    assert searched.tool_output.startswith("[e2] ")
    assert (finished.call, finished.tool_output) == (finish("e2, e1"), None)
    assert log.stopped_because is LoopStop.FINISHED
    assert log.handed_over_event_ids == ("e2", "e1")
    assert log.model_cost == ModelCost.total_of([COST_PER_CALL, COST_PER_CALL])
    assert result.agent_loop_cost == log.model_cost


def test_each_event_a_search_shows_is_cut_to_the_per_event_token_cap(
    protocol: ProtocolConstants,
) -> None:
    capped = protocol_with(protocol, "evidence.per_event_token_cap", 4)
    agent = FakeAgentModel([finish("e1")])
    arm = indexed_arm(capped, agent)

    result = arm.retrieve(QUERY, depth=10)

    # e1 renders as eight words; four fit only as three words and the one-word marker.
    assert loop_log(result).calls[0].tool_output == (
        "[e1] event_id=e1 timestamp_utc=2026-03-01T09:00:00+00:00 source_system=auth [truncated]\n"
        "[e3] event_id=e3 timestamp_utc=2026-03-01T09:02:00+00:00 source_system=auth [truncated]"
    )
    # What is handed over is whole: the verdict prompt cuts it again, to the same cap.
    assert result.evidence[0].rendered_text == render_event(
        EVENTS[0], RenderProfile.from_protocol(capped)
    )


def test_a_window_with_no_room_for_the_conversation_stops_before_the_agent_is_asked(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([finish("e3")])
    options = dict(OPTIONS) | {"context_window_tokens": window_leaving(protocol, 1)}
    arm = indexed_arm(protocol, agent, options)

    result = arm.retrieve(QUERY, depth=1)

    assert agent.transcripts == []
    # As if the budget had run out: the forced search showed e1 and e3, cut to depth 1.
    assert result.ranked_event_ids == ("e1",)
    assert loop_log(result).stopped_because is LoopStop.WINDOW_FULL


def test_a_conversation_exactly_filling_the_window_is_sent_and_one_past_it_is_not(
    protocol: ProtocolConstants,
) -> None:
    unlimited = FakeAgentModel([finish("e1")])
    indexed_arm(protocol, unlimited).retrieve(QUERY, depth=10)
    first_conversation_tokens = count_conversation_tokens(
        unlimited.transcripts[0], FakeTokenCounter().count
    )
    agent = FakeAgentModel([search("dns"), search("web")])
    options = dict(OPTIONS) | {
        "context_window_tokens": window_leaving(protocol, first_conversation_tokens)
    }
    arm = indexed_arm(protocol, agent, options)

    result = arm.retrieve(QUERY, depth=10)

    # The first call fits exactly and searches for dns; with e2 in it the next would not fit.
    assert len(agent.transcripts) == 1
    assert [logged.call for logged in loop_log(result).calls] == [
        search("when did bpotter use the vpn"),
        search("dns"),
    ]
    assert result.ranked_event_ids == ("e1", "e3", "e2")
    assert loop_log(result).stopped_because is LoopStop.WINDOW_FULL


def test_the_config_hash_names_the_agent_prompt(protocol: ProtocolConstants) -> None:
    result = indexed_arm(protocol, FakeAgentModel([finish("e1")])).retrieve(QUERY, depth=10)

    assert (
        result.config_hash
        == canonical_digest(
            {"arm_id": ARM_ID, "agent_prompt": "agent-prompt-v1", "options": OPTIONS}
        )[:12]
    )


@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        pytest.param(
            dict(OPTIONS) | {"agent_prompt": "agent-prompt-v0"},
            "a6_agent_bm25.agent_prompt is 'agent-prompt-v0'",
            id="other wording",
        ),
        pytest.param(
            {name: value for name, value in OPTIONS.items() if name != "agent_prompt"},
            "a6_agent_bm25.agent_prompt is None",
            id="no prompt named",
        ),
        pytest.param(
            {name: value for name, value in OPTIONS.items() if name != "context_window_tokens"},
            "a6_agent_bm25.context_window_tokens is None, not a positive count",
            id="no window",
        ),
        pytest.param(
            dict(OPTIONS) | {"context_window_tokens": 4000},
            "a context window of 4000 leaves nothing for the conversation",
            id="window all reply",
        ),
    ],
)
def test_options_this_arm_cannot_run_under_are_refused_by_name(
    protocol: ProtocolConstants, options: Mapping[str, ProtocolValue], refusal: str
) -> None:
    with pytest.raises(InvalidConfigurationError, match=refusal):
        AgentBm25Arm(dependencies_with(protocol, FakeAgentModel()), options)


def test_every_plan_running_the_agent_gives_it_what_it_needs(
    protocol: ProtocolConstants, config_directory: Path
) -> None:
    options_in_plans = [
        options
        for plan_path in sorted((config_directory / "sweeps").glob("*.toml"))
        for arm in read_sweep_plan(plan_path).arms
        if arm.arm_id == ARM_ID
        for options in arm.options_to_try
    ]

    assert options_in_plans
    for options in options_in_plans:
        assert options["agent_prompt"] == AGENT_PROMPT_ID
        assert options["generator_model"] == "Qwen/Qwen3-8B"
        AgentBm25Arm(dependencies_with(protocol, FakeAgentModel()), options)


def test_an_unknown_tool_is_answered_with_the_tools_and_spends_a_call(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([ToolCall("read_file", {"path": "/etc/passwd"}), finish("e1")])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert loop_log(result).calls[1].tool_output == (
        "No tool 'read_file'. Call one of: bm25_search, finish, as one JSON object."
    )


def test_a_reply_no_call_could_be_read_from_is_answered_with_why(
    protocol: ProtocolConstants,
) -> None:
    unreadable = ToolCall(
        UNREADABLE_CALL,
        {"reply": '{"tool": "bm25_search"'},
        unreadable_because="it is not valid JSON (Expecting ',' delimiter: line 1 column 23)",
    )
    agent = FakeAgentModel([unreadable, finish("e1")])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert loop_log(result).calls[1].tool_output == (
        "No call could be read from your reply: it is not valid JSON (Expecting ',' delimiter: "
        "line 1 column 23). Reply with exactly one JSON object calling one of: bm25_search, "
        "finish."
    )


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
            OPTIONS,
        )
