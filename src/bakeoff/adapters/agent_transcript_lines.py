"""Each case's agent loop as one JSON line, for a person asking why an agent arm answered as it did.

A5 and A6 choose their own evidence over up to eighty calls, and a verdict reached on no evidence
says nothing about why. Each arm-cell's loops go to
`agent_transcripts/<corpus>__<class>__<rung>__<arm>.jsonl` inside the run, committed by the same
rename as the tables beside them (`parquet_result_sink`), one line per case in the order the cases
were asked:

    {"query_id": "PL-0001", "question": "...", "arm_id": "a5_text_to_query",
     "config_hash": "...", "stopped_because": "call_budget_spent", "call_count": 80,
     "handed_over_event_ids": [], "refused_event_id_count": 0, "refused_event_ids": [],
     "model_cost": {"input_token_count": 912345, "output_token_count": 4120, "gpu_seconds": 301.7},
     "calls": [{"tool": "run_sql", "arguments": {"sql": "SELECT ..."},
                "output": "The query failed: Binder Error: ...",
                "cost": {"input_token_count": 1840, "output_token_count": 52, "gpu_seconds": 1.9}},
               ...]}

`stopped_because` is `finished`, `call_budget_spent` or `window_full`. A call's arguments are kept
whole: they are what the agent wrote, A5's SQL among them, and the output cap already bounds them.
Its output, the result or the error the tool answered with, is abridged: each line to
`OUTPUT_LINE_KEPT_CHARACTERS`, so every event a search showed and every row a query returned keeps
its id in view, then the whole to `OUTPUT_KEPT_CHARACTERS`, each cut marked. The model was shown
it whole, and the rung the run names shows it again. A call the arm made itself, A6's forced first
search, asked no model and has a null cost; a `finish` that returns nothing has a null output.
"""

from __future__ import annotations

import json
from typing import Final

from bakeoff.domain.agents import AgentLoopLog, LoggedCall, ModelCost
from bakeoff.domain.result_rows import results_table_name
from bakeoff.domain.run_configuration import RunConfiguration

OUTPUT_LINE_KEPT_CHARACTERS: Final = 400
OUTPUT_KEPT_CHARACTERS: Final = 4000
REFUSED_EVENT_IDS_KEPT: Final = 50
"""A query can make up an id for every row it returns; the count says how many it made up."""
_CUT_MARKER = " [cut]"


def agent_transcript_file_name(run_configuration: RunConfiguration) -> str:
    """Named for the cell as its tables are, then the arm: one file per arm and cell."""
    return f"{results_table_name(run_configuration)}__{run_configuration.arm_id}.jsonl"


def agent_transcript_line(run_configuration: RunConfiguration, log: AgentLoopLog) -> str:
    """One case's loop, most telling first: why it stopped and what it handed over, then each
    call in the order it was made."""
    record = {
        "query_id": log.query_id,
        "question": log.question,
        "arm_id": run_configuration.arm_id,
        "config_hash": run_configuration.config_hash,
        "stopped_because": log.stopped_because.value,
        "call_count": len(log.calls),
        "handed_over_event_ids": list(log.handed_over_event_ids),
        "refused_event_id_count": len(log.refused_event_ids),
        "refused_event_ids": list(log.refused_event_ids[:REFUSED_EVENT_IDS_KEPT]),
        "model_cost": _cost_record(log.model_cost),
        "calls": [_call_record(logged) for logged in log.calls],
    }
    return json.dumps(record)


def abridged(output: str) -> str:
    """`output` with each line cut to `OUTPUT_LINE_KEPT_CHARACTERS` and the whole to
    `OUTPUT_KEPT_CHARACTERS`, every cut marked, the last with how long the output was."""
    text = "\n".join(
        line
        if len(line) <= OUTPUT_LINE_KEPT_CHARACTERS
        else line[:OUTPUT_LINE_KEPT_CHARACTERS] + _CUT_MARKER
        for line in output.split("\n")
    )
    if len(text) <= OUTPUT_KEPT_CHARACTERS:
        return text
    return f"{text[:OUTPUT_KEPT_CHARACTERS]}{_CUT_MARKER} ({len(output)} characters in all)"


def _call_record(logged: LoggedCall) -> dict[str, object]:
    return {
        "tool": logged.call.tool_name,
        "arguments": dict(logged.call.arguments),
        "output": None if logged.tool_output is None else abridged(logged.tool_output),
        "cost": None if logged.cost is None else _cost_record(logged.cost),
    }


def _cost_record(cost: ModelCost) -> dict[str, object]:
    return {
        "input_token_count": cost.input_token_count,
        "output_token_count": cost.output_token_count,
        "gpu_seconds": cost.gpu_seconds,
    }
