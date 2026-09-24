"""What one case's agent loop looks like on disk: whole where it is what the agent wrote, abridged
where it is what a tool answered, and saying so wherever it was cut."""

from __future__ import annotations

import json
from types import MappingProxyType

from bakeoff.adapters.agent_transcript_lines import (
    OUTPUT_KEPT_CHARACTERS,
    OUTPUT_LINE_KEPT_CHARACTERS,
    REFUSED_EVENT_IDS_KEPT,
    abridged,
    agent_transcript_file_name,
    agent_transcript_line,
)
from bakeoff.domain.agents import (
    FINISH_TOOL,
    AgentLoopLog,
    LoggedCall,
    LoopStop,
    ModelCost,
    ToolCall,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import RunConfiguration

COST = ModelCost(input_token_count=2000, output_token_count=25, gpu_seconds=1.25)
A6_RUN = RunConfiguration(
    corpus_id="ait_lds",
    rung_size=1000,
    query_class=QueryClass.POINT_LOOKUP,
    arm_id="a6_agent_bm25",
    arm_options=MappingProxyType({}),
    generator_model_version="local-server:qwen3-8b",
    prompt_template_id="verdict-prompt-v2",
    evidence_block_format="id_then_text",
    generator_temperature=0.0,
    generator_max_output_tokens=4000,
    corpus_record_id="r1",
    corpus_manifest_hash="def456",
    rung_manifest_hash="ghi789",
    subsample_seed=20260918,
    normalisation_revision="0.1.0",
    template_miner_config_hash="jkl012",
    evidence_ordering_rule="chronological_by_timestamp",
    per_event_token_cap=512,
    hardware_profile="test",
    lockfile_hash="789abc",
)


def search(text: str) -> ToolCall:
    return ToolCall("bm25_search", {"query": text})


def log_of(*calls: LoggedCall, refused: tuple[str, ...] = ()) -> AgentLoopLog:
    return AgentLoopLog(
        query_id="PL-0001",
        question="Which host did svc-backup log on to?",
        calls=calls,
        stopped_because=LoopStop.FINISHED,
        handed_over_event_ids=("e2",),
        refused_event_ids=refused,
    )


def written(log: AgentLoopLog) -> dict[str, object]:
    record = json.loads(agent_transcript_line(A6_RUN, log))
    assert isinstance(record, dict)
    return record


def test_one_file_per_arm_and_cell_named_as_the_cells_tables_are() -> None:
    assert agent_transcript_file_name(A6_RUN) == "ait_lds__POINT_LOOKUP__1000__a6_agent_bm25.jsonl"


def test_a_line_says_why_the_loop_stopped_what_it_handed_over_and_what_it_cost() -> None:
    log = log_of(
        LoggedCall(search("svc-backup logon"), "[e1] 4625 failed\n[e2] 4624 logged on", None),
        LoggedCall(search("svc-backup WS-7"), "[e2] 4624 logged on", COST),
        LoggedCall(ToolCall(FINISH_TOOL, {"event_ids": "e2, e9"}), None, COST),
        refused=("e9",),
    )

    record = written(log)

    # The calls come last, so a person reads why the loop stopped before scrolling through them.
    assert list(record)[-1] == "calls"
    assert {key: value for key, value in record.items() if key != "calls"} == {
        "query_id": "PL-0001",
        "question": "Which host did svc-backup log on to?",
        "arm_id": "a6_agent_bm25",
        "config_hash": A6_RUN.config_hash,
        "stopped_because": "finished",
        "call_count": 3,
        "handed_over_event_ids": ["e2"],
        "refused_event_id_count": 1,
        "refused_event_ids": ["e9"],
        "model_cost": {"input_token_count": 4000, "output_token_count": 50, "gpu_seconds": 2.5},
    }


def test_a_call_the_arm_made_itself_costs_nothing_and_a_finish_shows_no_output() -> None:
    forced = LoggedCall(search("svc-backup logon"), "[e1] 4625 failed", None)
    finished = LoggedCall(ToolCall(FINISH_TOOL, {"event_ids": "e1"}), None, COST)

    record = written(log_of(forced, finished))

    assert record["calls"] == [
        {
            "tool": "bm25_search",
            "arguments": {"query": "svc-backup logon"},
            "output": "[e1] 4625 failed",
            "cost": None,
        },
        {
            "tool": "finish",
            "arguments": {"event_ids": "e1"},
            "output": None,
            "cost": {"input_token_count": 2000, "output_token_count": 25, "gpu_seconds": 1.25},
        },
    ]


def test_what_the_agent_wrote_is_kept_whole_however_long() -> None:
    sql = "SELECT event_id FROM events WHERE " + " OR ".join(["message ILIKE '%x%'"] * 400)
    call = LoggedCall(ToolCall("run_sql", {"sql": sql}), "Row count: 0.", COST)

    record = written(log_of(call))

    calls = record["calls"]
    assert isinstance(calls, list)
    assert calls[0]["arguments"] == {"sql": sql}


def test_a_short_output_is_kept_as_it_was() -> None:
    output = "Row count: 2. The first 2:\nevent_id=e1 | user_name=bpotter\nevent_id=e3 | user_name="

    assert abridged(output) == output


def test_every_event_a_search_showed_keeps_its_id_in_view_however_long_the_event() -> None:
    output = "\n".join(f"[e{number}] " + "x" * 2000 for number in range(1, 6))

    lines = abridged(output).splitlines()

    assert [line.split("]")[0] for line in lines] == ["[e1", "[e2", "[e3", "[e4", "[e5"]
    assert all(line.endswith(" [cut]") for line in lines)
    assert all(len(line) == OUTPUT_LINE_KEPT_CHARACTERS + len(" [cut]") for line in lines)


def test_an_output_past_the_whole_cap_is_cut_there_and_says_how_long_it_was() -> None:
    output = "\n".join(f"value={number}" for number in range(2000))

    kept = abridged(output)

    assert kept.startswith("value=0\nvalue=1\n")
    assert kept.endswith(f" [cut] ({len(output)} characters in all)")
    assert len(kept) < OUTPUT_KEPT_CHARACTERS + 50


def test_refused_ids_past_the_kept_number_are_counted_rather_than_listed() -> None:
    """A query can make up an id for every row it returns."""
    made_up = tuple(f"x{number}" for number in range(REFUSED_EVENT_IDS_KEPT + 30))

    record = written(log_of(LoggedCall(search("svc-backup"), "No results.", COST), refused=made_up))

    assert record["refused_event_id_count"] == REFUSED_EVENT_IDS_KEPT + 30
    assert record["refused_event_ids"] == list(made_up[:REFUSED_EVENT_IDS_KEPT])
