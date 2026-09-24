"""A5: an agent writing SQL against the rung's table, driven by a scripted model over a hand-built
rung whose attack events carry labels the agent must never see.

e1 09:00 vpn bpotter  vpn login bpotter     harrison / attacker_vpn
e2 09:01 dns          dns query intranet
e3 09:02 vpn bpotter  vpn logout bpotter    harrison / attacker_vpn
e4 09:03 web          web get index
e5 09:04 vpn mbrown   VPN LOGIN mbrown
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.adapters.text_to_query_arm import (
    ARM_ID,
    PROBE_TOOL,
    RUN_TOOL,
    SCHEMA_TOOL,
    TextToQueryArm,
)
from bakeoff.application.arm_registry import ArmDependencies, is_registered
from bakeoff.domain.agents import FINISH_TOOL, ToolCall
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.rendering import RenderProfile, render_event
from event_builders import make_event
from fake_agent_model import FakeAgentModel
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


def new_arm(protocol: ProtocolConstants, agent: FakeAgentModel) -> TextToQueryArm:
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
        {},
    )


def indexed_arm(protocol: ProtocolConstants, agent: FakeAgentModel) -> TextToQueryArm:
    arm = new_arm(protocol, agent)
    arm.index(SLICE)
    return arm


def answer_to(protocol: ProtocolConstants, call: ToolCall) -> str:
    """What the arm answers one call with, the agent finishing straight after it."""
    arm = indexed_arm(protocol, FakeAgentModel([call, finish(EVERY_EVENT_BY_TIME)]))
    arm.retrieve(QUERY, depth=10)
    return arm.turns_by_query_id[QUERY.query_id][0].tool_output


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

    arm.retrieve(QUERY, depth=10)

    # Three messages contain "vpn"; sorted, "VPN LOGIN mbrown" comes first and alone.
    assert arm.turns_by_query_id["PL-1"][0].tool_output == "message=VPN LOGIN mbrown"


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

    refused = arm.turns_by_query_id["PL-1"][0].tool_output
    assert refused == "Only one SELECT statement runs here; nothing else is allowed."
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

    (spent_turn,) = arm.turns_by_query_id["PL-1"]
    assert spent_turn.tool_output.endswith(
        "Nothing was handed over: finish needs one SELECT that runs and returns the event_id "
        "column."
    )
    assert agent.transcripts[1].calls_left == agent.transcripts[0].calls_left - 1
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

    assert len(arm.turns_by_query_id["PL-1"]) == budget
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

    arm.retrieve(QUERY, depth=10)
    arm.retrieve(replace(QUERY, query_id="PL-2"), depth=10)

    # The refused DROP is logged too; the probe is the arm's own statement, logged as a turn.
    assert arm.statements_by_query_id == {
        "PL-1": ("DROP TABLE events", "SELECT event_id FROM events"),
        "PL-2": ("SELECT event_id FROM events WHERE user_name = 'mbrown'",),
    }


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
