"""A5: an agent writing SQL against the rung's table, driven by a scripted model over a hand-built
rung whose attack events carry labels the agent must never see.

e1 09:00 vpn bpotter  vpn login bpotter     harrison / attacker_vpn
e2 09:01 dns          dns query intranet
e3 09:02 vpn bpotter  vpn logout bpotter    harrison / attacker_vpn
e4 09:03 web          web get index
e5 09:04 vpn mbrown   VPN LOGIN mbrown
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.adapters.text_to_query_arm import (
    ARM_ID,
    PROBE_TOOL,
    RUN_TOOL,
    SCHEMA_TOOL,
    TOOLS,
    TextToQueryArm,
)
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.domain.agents import (
    AGENT_PROMPT_ID,
    FINISH_TOOL,
    AgentLoopLog,
    LoopStop,
    ModelCost,
    ToolCall,
    ToolSpecification,
    count_conversation_tokens,
)
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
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

SETTINGS = "arms.a5_text_to_query"
EVENTS = (
    make_event(
        "e1",
        "09:00:00",
        source_system="vpn",
        user="bpotter",
        message="vpn login bpotter",
        run_id="harrison",
        step_label="attacker_vpn",
    ),
    make_event("e2", "09:01:00", source_system="dns", message="dns query intranet"),
    make_event(
        "e3",
        "09:02:00",
        source_system="vpn",
        user="bpotter",
        message="vpn logout bpotter",
        run_id="harrison",
        step_label="attacker_vpn",
    ),
    make_event("e4", "09:03:00", source_system="web", message="web get index"),
    make_event("e5", "09:04:00", source_system="vpn", user="mbrown", message="VPN LOGIN mbrown"),
)
ANSWER_KEY = ("label_run_id", "label_step_label", "harrison", "attacker_vpn")
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=5
)
QUERY = replace(make_query("PL-1"), text="when did bpotter use the vpn")
EVERY_EVENT_BY_TIME = "SELECT event_id FROM events ORDER BY timestamp_utc"
BPOTTER_EVENTS = "SELECT event_id FROM events WHERE user_name = 'bpotter' ORDER BY 1"
MBROWN_EVENTS = "SELECT event_id FROM events WHERE user_name = 'mbrown'"
NOBODY_EVENTS = "SELECT event_id FROM events WHERE user_name = 'nobody'"
OPTIONS: Mapping[str, ProtocolValue] = {
    "agent_model": "fake-agent",
    "agent_prompt": AGENT_PROMPT_ID,
    "context_window_tokens": 32768,
    "generator_model": "fake-word-tokeniser",
}


def new_arm(
    protocol: ProtocolConstants,
    agent: FakeAgentModel,
    options: Mapping[str, ProtocolValue] = OPTIONS,
) -> TextToQueryArm:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return TextToQueryArm(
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
        options,
    )


def indexed_arm(
    protocol: ProtocolConstants,
    agent: FakeAgentModel,
    options: Mapping[str, ProtocolValue] = OPTIONS,
) -> TextToQueryArm:
    arm = new_arm(protocol, agent, options)
    arm.index(SLICE)
    return arm


def window_leaving(protocol: ProtocolConstants, conversation_tokens: int) -> int:
    """The window whose room for the conversation, once the reply is reserved, is exactly this."""
    return conversation_tokens + protocol.require_integer("generator.max_output_tokens")


def loop_log(result: RetrievalResult) -> AgentLoopLog:
    """What the loop did, which A5 hands back with every retrieval."""
    assert result.agent_loop_log is not None
    return result.agent_loop_log


def output_of(result: RetrievalResult, position: int) -> str:
    """What the arm answered the agent's call at `position`, the first being 0."""
    output = loop_log(result).calls[position].tool_output
    assert output is not None
    return output


def statements_in(result: RetrievalResult) -> tuple[str, ...]:
    """Every statement the agent wrote, in the order it wrote them."""
    return tuple(
        logged.call.arguments["sql"]
        for logged in loop_log(result).calls
        if logged.call.tool_name in (RUN_TOOL, FINISH_TOOL)
    )


def answer_to(protocol: ProtocolConstants, call: ToolCall) -> str:
    """What the arm answers one call with, the agent finishing straight after it."""
    arm = indexed_arm(protocol, FakeAgentModel([call, finish(EVERY_EVENT_BY_TIME)]))
    return output_of(arm.retrieve(QUERY, depth=10), 0)


def protocol_with(protocol: ProtocolConstants, key: str, value: ProtocolValue) -> ProtocolConstants:
    entry = protocol.require_entry(SETTINGS)
    settings = dict(protocol.require_mapping(SETTINGS)) | {key: value}
    return replace(
        protocol, entries=dict(protocol.entries) | {SETTINGS: replace(entry, value=settings)}
    )


def run_sql(sql: str) -> ToolCall:
    return ToolCall(RUN_TOOL, {"sql": sql})


def probe(column: str, term: str) -> ToolCall:
    return ToolCall(PROBE_TOOL, {"column": column, "term": term})


def finish(sql: str) -> ToolCall:
    return ToolCall(FINISH_TOOL, {"sql": sql})


def test_the_arm_is_registered() -> None:
    assert is_registered(ARM_ID)


def test_the_tools_are_worded_as_agent_prompt_v1() -> None:
    """A wording change fails here: it is a new AGENT_PROMPT_ID, and a new plan with it."""
    assert AGENT_PROMPT_ID == "agent-prompt-v1"
    assert (
        ToolSpecification(SCHEMA_TOOL, "Show the events table's columns and a few rows.", {}),
        ToolSpecification(
            PROBE_TOOL,
            "List the distinct values of one column that contain a term, ignoring case.",
            {"column": "a column of the table", "term": "the text to look for"},
        ),
        ToolSpecification(
            RUN_TOOL,
            "Run one SELECT on the events table; returns how many rows it found and the first "
            "ones.",
            {"sql": "one DuckDB SELECT statement"},
        ),
        ToolSpecification(
            FINISH_TOOL,
            "End the search and hand over what answers the question.",
            {"sql": "the final SELECT; it must return the event_id column"},
        ),
    ) == TOOLS


def test_the_schema_tool_shows_the_column_types_and_three_rows_and_no_label(
    protocol: ProtocolConstants,
) -> None:
    described = answer_to(protocol, ToolCall(SCHEMA_TOOL, {}))

    header, sample_heading, *sample_rows = described.splitlines()
    assert "event_id VARCHAR" in header
    assert "timestamp_utc TIMESTAMP" in header
    assert "template_parameters VARCHAR[]" in header
    assert sample_heading == "Sample rows:"
    # schema_tool_sample_rows = 3, and the table is in time order: e1, e2, e3.
    assert [row.split(" | ")[0] for row in sample_rows] == [
        "event_id=e1",
        "event_id=e2",
        "event_id=e3",
    ]
    assert not [leak for leak in ANSWER_KEY if leak in described]


def test_select_star_never_returns_a_label_column(protocol: ProtocolConstants) -> None:
    output = answer_to(protocol, run_sql("SELECT * FROM events"))

    assert "event_id=e1" in output
    assert not [leak for leak in ANSWER_KEY if leak in output]


def test_a_label_column_named_outright_does_not_exist(protocol: ProtocolConstants) -> None:
    output = answer_to(protocol, run_sql("SELECT event_id, label_step_label FROM events"))

    assert output.startswith("The query failed: Binder Error")
    assert "attacker_vpn" not in output


def test_the_probe_finds_values_containing_the_term_whatever_their_case(
    protocol: ProtocolConstants,
) -> None:
    output = answer_to(protocol, probe("message", "VPN login"))

    # e1 and e5 contain it in either case; e3's "logout" does not. Sorted, upper case first.
    assert output.splitlines() == ["message=VPN LOGIN mbrown", "message=vpn login bpotter"]


def test_the_probe_shows_no_more_values_than_its_limit(protocol: ProtocolConstants) -> None:
    arm = indexed_arm(
        protocol_with(protocol, "value_probe_limit", 1),
        FakeAgentModel([probe("message", "vpn"), finish(EVERY_EVENT_BY_TIME)]),
    )

    result = arm.retrieve(QUERY, depth=10)

    # Three messages contain "vpn"; sorted, "VPN LOGIN mbrown" comes first and alone.
    assert output_of(result, 0) == "message=VPN LOGIN mbrown"


@pytest.mark.parametrize("column", ["label_run_id", "label_step_label", "colour"])
def test_the_probe_refuses_a_column_the_table_does_not_have(
    protocol: ProtocolConstants, column: str
) -> None:
    output = answer_to(protocol, probe(column, "harrison"))

    refusal, listed_columns = output.split(" The columns are: ")
    assert refusal == f"No column {column!r}."
    assert "event_id" in listed_columns
    assert "label" not in listed_columns


def test_run_sql_reports_the_row_count_and_only_the_first_rows(
    protocol: ProtocolConstants,
) -> None:
    output = answer_to(protocol, run_sql("SELECT event_id, user_name FROM events ORDER BY 1"))

    # Five rows; count_plus_first_3_rows shows e1, e2 and e3. e2 has no user.
    assert output.splitlines() == [
        "Row count: 5. The first 3:",
        "event_id=e1 | user_name=bpotter",
        "event_id=e2 | user_name=",
        "event_id=e3 | user_name=bpotter",
    ]


def test_a_query_that_finds_nothing_says_so(protocol: ProtocolConstants) -> None:
    output = answer_to(protocol, run_sql("SELECT event_id FROM events WHERE user_name = 'nobody'"))

    assert output == "Row count: 0."


def test_finish_hands_over_its_event_ids_in_its_order_cut_to_depth(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([finish("SELECT event_id FROM events ORDER BY timestamp_utc DESC;")])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=3)

    # Latest first is e5, e4, e3, e2, e1; the three asked for are e5, e4, e3.
    assert result.ranked_event_ids == ("e5", "e4", "e3")
    assert result.evidence[0].rendered_text == render_event(
        EVENTS[4], RenderProfile.from_protocol(protocol)
    )


def test_finish_drops_event_ids_the_rung_does_not_hold_before_cutting_to_depth(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel(
        [
            finish(
                "SELECT event_id FROM (VALUES ('e9', 1), ('e2', 2), ('e2', 3), ('e1', 4), "
                "('e3', 5)) AS chosen(event_id, position) ORDER BY position"
            )
        ]
    )

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=2)

    # e9 is made up and dropped, the second e2 is a repeat; of e2, e1, e3 the first two remain.
    assert result.ranked_event_ids == ("e2", "e1")
    assert loop_log(result).refused_event_ids == ("e9",)


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TABLE events",
        "INSERT INTO events (event_id) VALUES ('e9')",
        "COPY events TO '{directory}/events.csv'",
        "SET enable_external_access = true",
        "SELECT event_id FROM events; DROP TABLE events",
    ],
    ids=["drop", "insert", "copy", "set", "two_statements"],
)
def test_anything_but_a_single_select_is_refused_and_the_table_survives(
    protocol: ProtocolConstants, tmp_path: Path, statement: str
) -> None:
    agent = FakeAgentModel(
        [run_sql(statement.format(directory=tmp_path.as_posix())), finish(EVERY_EVENT_BY_TIME)]
    )
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert output_of(result, 0) == "Only one SELECT statement runs here; nothing else is allowed."
    assert result.ranked_event_ids == ("e1", "e2", "e3", "e4", "e5")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("reader", ["read_csv", "read_text"])
def test_reading_a_file_inside_a_select_fails_with_a_message(
    protocol: ProtocolConstants, tmp_path: Path, reader: str
) -> None:
    answer_key = tmp_path / "answer_key.csv"
    answer_key.write_text("event_id,label_step_label\ne1,attacker_vpn\n", encoding="utf-8")

    output = answer_to(protocol, run_sql(f"SELECT * FROM {reader}('{answer_key.as_posix()}')"))

    assert output.startswith("The query failed: Permission Error")
    assert "attacker_vpn" not in output


@pytest.mark.parametrize(
    "final_sql",
    [
        "SELECT message FROM events",
        "SELECT event_id FROM nowhere",
        "DELETE FROM events",
    ],
    ids=["no_event_id_column", "fails", "refused"],
)
def test_a_finish_that_hands_over_nothing_spends_a_call_and_the_loop_goes_on(
    protocol: ProtocolConstants, final_sql: str
) -> None:
    agent = FakeAgentModel(
        [
            finish(final_sql),
            finish("SELECT event_id FROM events WHERE user_name = 'bpotter' ORDER BY 1"),
        ]
    )
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert output_of(result, 0).endswith(
        "Nothing was handed over: finish needs one SELECT that runs and returns the event_id "
        "column."
    )
    assert agent.transcripts[1].calls_left == agent.transcripts[0].calls_left - 1
    assert result.ranked_event_ids == ("e1", "e3")


def test_a_finish_that_returns_no_rows_is_told_so_and_the_loop_goes_on(
    protocol: ProtocolConstants,
) -> None:
    """A filter matching no row is far more often a wrong guess at a value than the answer, and
    ending the loop there handed the verdict nothing, with what run_sql had found forgotten."""
    agent = FakeAgentModel([run_sql(BPOTTER_EVENTS), finish(NOBODY_EVENTS), finish(MBROWN_EVENTS)])
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert output_of(result, 1) == (
        "Row count: 0.\nNothing was handed over: the query returned no rows. To hand over no "
        "events, call finish with the same SELECT again."
    )
    assert len(agent.transcripts) == 3
    assert result.ranked_event_ids == ("e5",)


def test_a_finish_repeated_after_it_returned_no_rows_hands_over_nothing(
    protocol: ProtocolConstants,
) -> None:
    """The agent was told the query finds nothing and chose it again: that is its answer, and on
    a null query it is the right one."""
    agent = FakeAgentModel([run_sql(BPOTTER_EVENTS), finish(NOBODY_EVENTS), finish(NOBODY_EVENTS)])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    assert len(agent.transcripts) == 3
    assert result.ranked_event_ids == ()


def test_a_query_that_finds_nothing_does_not_replace_what_an_earlier_one_found(
    protocol: ProtocolConstants,
) -> None:
    # Once the script runs out the fake keeps calling finish with no SQL, spending the budget.
    agent = FakeAgentModel([run_sql(BPOTTER_EVENTS), run_sql(NOBODY_EVENTS), finish(NOBODY_EVENTS)])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    assert result.ranked_event_ids == ("e1", "e3")


def test_an_agent_that_spends_its_budget_hands_over_its_last_query_with_event_ids(
    protocol: ProtocolConstants,
) -> None:
    budget = protocol.require_mapping(SETTINGS)["call_budget"]
    # Once the script runs out the fake keeps calling finish with no SQL, which never hands over.
    agent = FakeAgentModel(
        [
            run_sql("SELECT event_id FROM events WHERE source_system = 'vpn'"),
            run_sql("SELECT event_id FROM events WHERE user_name = 'mbrown'"),
            run_sql("SELECT count(*) AS vpn_events FROM events WHERE source_system = 'vpn'"),
        ]
    )
    arm = indexed_arm(protocol, agent)

    result = arm.retrieve(QUERY, depth=10)

    assert len(loop_log(result).calls) == budget
    assert loop_log(result).stopped_because is LoopStop.CALL_BUDGET_SPENT
    # The count has no event_id column, so the mbrown query before it is the last that counts.
    assert result.ranked_event_ids == ("e5",)


def test_every_statement_the_agent_writes_is_logged_per_query(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel(
        [
            run_sql("DROP TABLE events"),
            finish("SELECT event_id FROM events"),
            probe("message", "vpn"),
            finish("SELECT event_id FROM events WHERE user_name = 'mbrown'"),
        ]
    )
    arm = indexed_arm(protocol, agent)

    first = arm.retrieve(QUERY, depth=10)
    second = arm.retrieve(replace(QUERY, query_id="PL-2"), depth=10)

    # The refused DROP is logged too; the probe is the arm's own statement, logged as its call.
    assert [statements_in(first), statements_in(second)] == [
        ("DROP TABLE events", "SELECT event_id FROM events"),
        ("SELECT event_id FROM events WHERE user_name = 'mbrown'",),
    ]
    assert [logged.call.tool_name for logged in loop_log(second).calls] == [PROBE_TOOL, FINISH_TOOL]


def test_the_log_keeps_each_statement_with_its_error_or_result_and_what_it_cost(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([run_sql("SELECT event_id FROM nowhere"), finish(BPOTTER_EVENTS)])

    result = indexed_arm(protocol, agent).retrieve(QUERY, depth=10)

    log = loop_log(result)
    failed, finished = log.calls
    assert output_of(result, 0).startswith("The query failed: Catalog Error")
    assert output_of(result, 1).startswith("Row count: 2. The first 2:")
    assert (failed.cost, finished.cost) == (COST_PER_CALL, COST_PER_CALL)
    assert log.stopped_because is LoopStop.FINISHED
    assert log.handed_over_event_ids == ("e1", "e3")
    assert result.agent_loop_cost == ModelCost.total_of([COST_PER_CALL, COST_PER_CALL])


def test_an_unknown_tool_is_answered_with_the_tool_list(protocol: ProtocolConstants) -> None:
    output = answer_to(protocol, ToolCall("read_file", {"path": "/etc/passwd"}))

    assert output == (
        "No tool 'read_file'. Call one of: describe_schema, probe_values, run_sql, finish, "
        "as one JSON object."
    )


def test_retrieving_before_indexing_is_refused_before_the_model_is_asked(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel()

    with pytest.raises(IndexBuildError, match="retrieve before index"):
        new_arm(protocol, agent).retrieve(QUERY, depth=10)

    assert agent.transcripts == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("value_probe", "SELECT DISTINCT col ... LIKE 'term%'"),
        ("log_every_query", False),
        ("execution_returns", "every_row"),
        ("call_budget", 0),
    ],
)
def test_a_protocol_asking_for_something_this_arm_does_not_do_is_refused(
    protocol: ProtocolConstants, key: str, value: ProtocolValue
) -> None:
    with pytest.raises(InvalidConfigurationError, match=f"a5_text_to_query.{key}"):
        new_arm(protocol_with(protocol, key, value), FakeAgentModel())


def test_a_result_past_the_row_limit_is_cut_there_and_says_so(protocol: ProtocolConstants) -> None:
    """A query can return far more rows than a rung holds (a cross join); counting stops at the
    limit rather than holding the whole result (`result_row_limit`)."""
    limited = protocol_with(protocol, "result_row_limit", 3)

    output = answer_to(limited, run_sql("SELECT * FROM range(1000)"))

    assert output.startswith("Row count: more than 3; only those are kept.")


def test_a_query_stopped_by_the_timeout_says_so(protocol: ProtocolConstants) -> None:
    """DuckDB has no statement timeout, so the arm interrupts the connection itself."""
    limited = protocol_with(protocol, "query_timeout_seconds", 1)

    output = answer_to(limited, run_sql("SELECT count(*) FROM range(100000000000)"))

    assert output == "The query ran past 1 s and was stopped."


def test_a_window_with_no_room_for_the_conversation_stops_before_the_agent_is_asked(
    protocol: ProtocolConstants,
) -> None:
    agent = FakeAgentModel([finish(EVERY_EVENT_BY_TIME)])
    options = dict(OPTIONS) | {"context_window_tokens": window_leaving(protocol, 1)}
    arm = indexed_arm(protocol, agent, options)

    result = arm.retrieve(QUERY, depth=10)

    # As if the budget had run out before any query returned an event_id: nothing to hand over.
    assert agent.transcripts == []
    assert result.ranked_event_ids == ()
    assert loop_log(result).stopped_because is LoopStop.WINDOW_FULL


def test_a_conversation_exactly_filling_the_window_is_sent_and_one_past_it_is_not(
    protocol: ProtocolConstants,
) -> None:
    unlimited = FakeAgentModel([finish(EVERY_EVENT_BY_TIME)])
    indexed_arm(protocol, unlimited).retrieve(QUERY, depth=10)
    first_conversation_tokens = count_conversation_tokens(
        unlimited.transcripts[0], FakeTokenCounter().count
    )
    agent = FakeAgentModel(
        [
            run_sql("SELECT event_id FROM events WHERE user_name = 'bpotter' ORDER BY 1"),
            finish(EVERY_EVENT_BY_TIME),
        ]
    )
    options = dict(OPTIONS) | {
        "context_window_tokens": window_leaving(protocol, first_conversation_tokens)
    }
    arm = indexed_arm(protocol, agent, options)

    result = arm.retrieve(QUERY, depth=10)

    # The first call fits exactly; with its output in the conversation the finish would not, so
    # what the bpotter query returned is handed over, as if the budget had run out.
    assert len(agent.transcripts) == 1
    assert result.ranked_event_ids == ("e1", "e3")
    assert loop_log(result).stopped_because is LoopStop.WINDOW_FULL


def test_an_agent_that_finishes_did_not_run_out_of_window(protocol: ProtocolConstants) -> None:
    arm = indexed_arm(protocol, FakeAgentModel([finish(EVERY_EVENT_BY_TIME)]))

    result = arm.retrieve(QUERY, depth=10)

    assert loop_log(result).stopped_because is LoopStop.FINISHED


def test_the_config_hash_names_the_agent_prompt(protocol: ProtocolConstants) -> None:
    arm = indexed_arm(protocol, FakeAgentModel([finish(EVERY_EVENT_BY_TIME)]))

    result = arm.retrieve(QUERY, depth=10)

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
            "a5_text_to_query.agent_prompt is 'agent-prompt-v0'",
            id="other wording",
        ),
        pytest.param(
            {name: value for name, value in OPTIONS.items() if name != "agent_prompt"},
            "a5_text_to_query.agent_prompt is None",
            id="no prompt named",
        ),
        pytest.param(
            {name: value for name, value in OPTIONS.items() if name != "context_window_tokens"},
            "a5_text_to_query.context_window_tokens is None, not a positive count",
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
        new_arm(protocol, FakeAgentModel(), options)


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
        new_arm(protocol, FakeAgentModel(), options)
