"""A5: an agent model writing SQL against the rung's own table (BUILD-PLAN phase 6).

The only arm that can filter exactly and aggregate. Frozen at `arms.a5_text_to_query`: a schema
tool showing `schema_tool_sample_rows` rows, a value probe (`SELECT DISTINCT col ... ILIKE
'%term%'`, at most `value_probe_limit` values), execution that returns the row count and the first
rows (`count_plus_first_N_rows`), a `call_budget`, and every query logged. The only agentic
text-to-SQL evidence made 1.51 SQL calls per query at 91.4% [2510.25997].

The table is the rung as the store holds it minus the two label columns: they are the answer key,
and an arm that could select them would be reading gold. Before the agent writes a line, the
connection has external access switched off and its configuration locked, and a statement runs
only when DuckDB's own parser reads it as exactly one SELECT, so the agent can read that one table
and nothing else. What runs is the statement the parser judged, not the text it was judged from.

What A5 hands over is what its `finish` query returns, in its order, cut to the depth asked for,
and only events the rung holds: a query can make up an `event_id`, and a made-up one is not
retrieved. A `finish` that returns no rows hands over nothing only when the agent repeats it. The
first time, the agent is told the query found nothing, the call is spent and the loop goes on: a
filter that matches no row is far more often a wrong guess at a value than the answer, and ending
there left the verdict with no evidence at all. An agent that spends the whole budget hands over
what its last query to return event ids returned; one that found nothing is no reason to forget
what an earlier one found. Each output is small, but every one stays in the conversation, so the
loop also stops, as if the budget had run out, before a call would not fit the model's window.

Every call, every statement among them, refused ones included, goes back with the evidence with
what it returned and cost and why the loop stopped (`AgentLoopLog`), and a mode-E run writes it
down: that is `log_every_query`. A made-up `event_id` is refused there by name.
"""

from __future__ import annotations

import functools
import re
import threading
from collections.abc import Mapping, Sequence

import duckdb
import pyarrow as pa

from bakeoff.adapters.event_row import EVENT_COLUMNS, LABEL_COLUMNS, arrow_type_of, to_event_row
from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import AgentModel, Retriever, TokenCounter
from bakeoff.domain.agents import (
    AGENT_PROMPT_ID,
    FINISH_TOOL,
    AgentLoopLog,
    AgentTranscript,
    AgentTurn,
    LoggedCall,
    LoopStop,
    ToolCall,
    ToolSpecification,
    answer_to_a_call_no_tool_takes,
    count_conversation_tokens,
    finish_tool,
    require_agent_prompt,
    require_conversation_token_limit,
    require_positive_count,
)
from bakeoff.domain.chunking import ChunkingOptions
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderedRung, RenderProfile
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence

ARM_ID = "a5_text_to_query"
_SETTINGS_PATH = "arms.a5_text_to_query"
TABLE = "events"
EVENT_ID_COLUMN = "event_id"
QUERYABLE_COLUMNS: tuple[str, ...] = tuple(
    column for column in EVENT_COLUMNS if column not in LABEL_COLUMNS
)
SCHEMA_TOOL = "describe_schema"
PROBE_TOOL = "probe_values"
RUN_TOOL = "run_sql"
VALUE_PROBE = "SELECT DISTINCT col ... ILIKE '%term%'"
_IMPLEMENTED: Mapping[str, ProtocolValue] = {"value_probe": VALUE_PROBE, "log_every_query": True}
_EXECUTION_RETURNS = re.compile(r"count_plus_first_(\d+)_rows")
_NOTHING_HANDED_OVER = (
    "Nothing was handed over: finish needs one SELECT that runs and returns the "
    f"{EVENT_ID_COLUMN} column."
)
_NO_ROWS_HANDED_OVER = (
    "Nothing was handed over: the query returned no rows. To hand over no events, call finish "
    "with the same SELECT again."
)

TOOLS = (
    ToolSpecification(SCHEMA_TOOL, f"Show the {TABLE} table's columns and a few rows.", {}),
    ToolSpecification(
        PROBE_TOOL,
        "List the distinct values of one column that contain a term, ignoring case.",
        {"column": "a column of the table", "term": "the text to look for"},
    ),
    ToolSpecification(
        RUN_TOOL,
        f"Run one SELECT on the {TABLE} table; returns how many rows it found and the first ones.",
        {"sql": "one DuckDB SELECT statement"},
    ),
    finish_tool("sql", f"the final SELECT; it must return the {EVENT_ID_COLUMN} column"),
)
"""Part of what the agent is shown: a change of wording here is a new `AGENT_PROMPT_ID`."""


class TextToQueryArm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        protocol = dependencies.protocol
        settings = protocol.require_mapping(_SETTINGS_PATH)
        for key, implemented in _IMPLEMENTED.items():
            if settings.get(key) != implemented:
                raise InvalidConfigurationError(
                    f"{_SETTINGS_PATH}.{key} is {settings.get(key)!r}; this arm implements "
                    f"{implemented!r}"
                )
        execution_returns = _EXECUTION_RETURNS.fullmatch(str(settings.get("execution_returns")))
        if execution_returns is None:
            raise InvalidConfigurationError(
                f"{_SETTINGS_PATH}.execution_returns is {settings.get('execution_returns')!r}; "
                "this arm implements count_plus_first_N_rows"
            )
        self._shown_row_count = int(execution_returns.group(1))
        self._sample_row_count = require_positive_count(
            settings, _SETTINGS_PATH, "schema_tool_sample_rows"
        )
        self._value_probe_limit = require_positive_count(
            settings, _SETTINGS_PATH, "value_probe_limit"
        )
        self._call_budget = require_positive_count(settings, _SETTINGS_PATH, "call_budget")
        self._query_timeout_seconds = require_positive_count(
            settings, _SETTINGS_PATH, "query_timeout_seconds"
        )
        self._result_row_limit = require_positive_count(
            settings, _SETTINGS_PATH, "result_row_limit"
        )
        self._query_memory_limit = str(settings.get("query_memory_limit", ""))
        if not self._query_memory_limit:
            raise InvalidConfigurationError(f"{_SETTINGS_PATH}.query_memory_limit is required")
        require_agent_prompt(ARM_ID, options)
        self._conversation_token_limit = require_conversation_token_limit(
            ARM_ID, options, protocol.require_integer("generator.max_output_tokens")
        )
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._token_counter: TokenCounter = dependencies.new_token_counter(options)
        self._agent: AgentModel = dependencies.new_agent_model(options)
        self._options = dict(options)
        self._configuration_digest = canonical_digest(
            {"arm_id": ARM_ID, "agent_prompt": AGENT_PROMPT_ID, "options": self._options}
        )[:12]
        self._render_profile = RenderProfile.from_protocol(protocol)
        self._chunking = ChunkingOptions.from_protocol(protocol)
        self._rung = RenderedRung.of((), self._render_profile, self._chunking)
        self._event_ids: frozenset[str] = frozenset()
        self._connection: duckdb.DuckDBPyConnection | None = None

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        events = tuple(self._event_store.read(corpus_slice))
        self._rung = RenderedRung.of(events, self._render_profile, self._chunking)
        self._event_ids = frozenset(event.event_id for event in events)
        started_seconds = self._clock.monotonic_seconds()
        table = _queryable_table_of(events)
        if self._connection is not None:
            self._connection.close()
        self._connection = _locked_database_holding(table, self._query_memory_limit)
        return IndexStatistics(
            document_count=table.num_rows,
            build_seconds=self._clock.monotonic_seconds() - started_seconds,
            size_bytes=table.nbytes,
        )

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        connection = self._connection
        if connection is None:
            raise IndexBuildError(f"{ARM_ID}: retrieve before index; there is no table to query")
        started_seconds = self._clock.monotonic_seconds()
        # The whole conversation is sent again before every call; counting each text once per
        # query keeps a long loop from tokenising its first output once for every call after it.
        count_tokens = functools.cache(self._token_counter.count)
        turns: list[AgentTurn] = []
        logged: list[LoggedCall] = []
        last_event_ids: tuple[str, ...] = ()
        finishes_that_found_nothing: set[str] = set()
        stopped_because = LoopStop.CALL_BUDGET_SPENT
        while len(turns) < self._call_budget:
            transcript = AgentTranscript(
                query.text, TOOLS, tuple(turns), self._call_budget - len(turns)
            )
            if count_conversation_tokens(transcript, count_tokens) > self._conversation_token_limit:
                stopped_because = LoopStop.WINDOW_FULL
                break
            reply = self._agent.next_call(transcript)
            call = reply.call
            if call.tool_name not in (RUN_TOOL, FINISH_TOOL):
                output = self._answer(connection, call)
            else:
                sql = call.arguments.get("sql", "")
                output, event_ids = self._run(connection, sql)
                if call.tool_name == FINISH_TOOL:
                    if event_ids is None:
                        output = f"{output}\n{_NOTHING_HANDED_OVER}"
                    elif event_ids or sql in finishes_that_found_nothing:
                        last_event_ids = event_ids
                        stopped_because = LoopStop.FINISHED
                    else:
                        finishes_that_found_nothing.add(sql)
                        output = f"{output}\n{_NO_ROWS_HANDED_OVER}"
                elif event_ids:
                    last_event_ids = event_ids
            logged.append(LoggedCall(call, output, reply.cost))
            if stopped_because is LoopStop.FINISHED:
                break
            turns.append(AgentTurn(call, output))
        event_ids_in_rung = tuple(
            event_id for event_id in last_event_ids if event_id in self._event_ids
        )
        handed_over = event_ids_in_rung[:depth]
        elapsed_seconds = self._clock.monotonic_seconds() - started_seconds
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=event_id,
                    rendered_text=self._rung.text_of(event_id),
                    score=1.0 / rank,
                    rank=rank,
                )
                for rank, event_id in enumerate(handed_over, start=1)
            ),
            retrieval_latency_ms=elapsed_seconds * 1000.0,
            config_hash=self._configuration_digest,
            agent_loop_log=AgentLoopLog(
                query_id=query.query_id,
                question=query.text,
                calls=tuple(logged),
                stopped_because=stopped_because,
                handed_over_event_ids=handed_over,
                refused_event_ids=tuple(
                    event_id for event_id in last_event_ids if event_id not in self._event_ids
                ),
            ),
        )

    def _answer(self, connection: duckdb.DuckDBPyConnection, call: ToolCall) -> str:
        if call.tool_name == SCHEMA_TOOL:
            return self._describe_table(connection)
        if call.tool_name == PROBE_TOOL:
            column, term = call.arguments.get("column", ""), call.arguments.get("term", "")
            return self._probe(connection, column, term)
        return answer_to_a_call_no_tool_takes(call, TOOLS)

    def _describe_table(self, connection: duckdb.DuckDBPyConnection) -> str:
        cursor = connection.execute(f"SELECT * FROM {TABLE} LIMIT {self._sample_row_count}")
        columns = ", ".join(f"{name} {column_type}" for name, column_type, *_ in cursor.description)
        sample = _rows_as_text(_column_names_of(cursor), cursor.fetchall())
        return f"Table {TABLE}({columns})\nSample rows:\n{sample}"

    def _probe(self, connection: duckdb.DuckDBPyConnection, column: str, term: str) -> str:
        if column not in QUERYABLE_COLUMNS:
            return f"No column {column!r}. The columns are: {', '.join(QUERYABLE_COLUMNS)}."
        # Sorted, so the same probe shows the same values whenever the limit cuts the list short.
        cursor = connection.execute(
            f"SELECT DISTINCT {column} FROM {TABLE} WHERE CAST({column} AS VARCHAR) ILIKE ? "
            f"ORDER BY {column} LIMIT {self._value_probe_limit}",
            [f"%{term}%"],
        )
        return _rows_as_text(_column_names_of(cursor), cursor.fetchall())

    def _run(
        self, connection: duckdb.DuckDBPyConnection, sql: str
    ) -> tuple[str, tuple[str, ...] | None]:
        """What one statement shows the agent, and the event ids it returned, first mention kept,
        or `None` when it did not run or has no `event_id` column."""
        statement = _single_select_in(sql)
        if isinstance(statement, str):
            return statement, None
        # DuckDB has no statement timeout, so a timer interrupts the connection instead; rows are
        # streamed and counting stops past `result_row_limit`, so no result is ever held whole.
        timer = threading.Timer(self._query_timeout_seconds, connection.interrupt)
        timer.start()
        try:
            cursor = connection.execute(statement)
            column_names = _column_names_of(cursor)
            rows: list[tuple[object, ...]] = []
            while len(rows) <= self._result_row_limit:
                batch = cursor.fetchmany(self._result_row_limit + 1 - len(rows))
                if not batch:
                    break
                rows += batch
        except duckdb.InterruptException:
            return f"The query ran past {self._query_timeout_seconds} s and was stopped.", None
        except duckdb.Error as failure:
            return f"The query failed: {failure}", None
        finally:
            timer.cancel()
        if len(rows) > self._result_row_limit:
            rows = rows[: self._result_row_limit]
            output = f"Row count: more than {self._result_row_limit}; only those are kept."
        else:
            output = f"Row count: {len(rows)}."
        first_rows = rows[: self._shown_row_count]
        if first_rows:
            output += f" The first {len(first_rows)}:\n{_rows_as_text(column_names, first_rows)}"
        if EVENT_ID_COLUMN not in column_names:
            return output, None
        position = column_names.index(EVENT_ID_COLUMN)
        return output, tuple(dict.fromkeys(str(row[position]) for row in rows))


def _queryable_table_of(events: Sequence[NormalizedEvent]) -> pa.Table:
    rows = [to_event_row(event) for event in events]
    return pa.table(
        {column: [getattr(row, column) for row in rows] for column in QUERYABLE_COLUMNS},
        schema=pa.schema([pa.field(column, arrow_type_of(column)) for column in QUERYABLE_COLUMNS]),
    )


def _locked_database_holding(table: pa.Table, memory_limit: str) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    connection.register("rung", table)
    connection.execute(
        f"CREATE TABLE {TABLE} AS SELECT * FROM rung ORDER BY timestamp_utc, {EVENT_ID_COLUMN}"
    )
    connection.unregister("rung")
    connection.execute("SET memory_limit = ?", [memory_limit])
    connection.execute("SET enable_external_access = false")
    connection.execute("SET lock_configuration = true")
    return connection


def _single_select_in(sql: str) -> duckdb.Statement | str:
    """The one SELECT DuckDB's own parser reads in `sql`, or why nothing will run."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as unparseable:
        return f"The query does not parse: {unparseable}"
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        return "Only one SELECT statement runs here; nothing else is allowed."
    return statements[0]


def _column_names_of(cursor: duckdb.DuckDBPyConnection) -> list[str]:
    return [description[0] for description in cursor.description]


def _rows_as_text(column_names: Sequence[str], rows: Sequence[tuple[object, ...]]) -> str:
    if not rows:
        return "(no rows)"
    return "\n".join(
        " | ".join(f"{name}={value}" for name, value in zip(column_names, row, strict=True))
        for row in rows
    )


@register_arm(ARM_ID)
def build_text_to_query_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return TextToQueryArm(dependencies, options)
