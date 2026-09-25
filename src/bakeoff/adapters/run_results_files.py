"""A committed run read back: its manifest, each cell's means and what each query scored
(`parquet_result_sink`), or, for mode E, each verdict table and what each case scored.

A run reported before per-query tables were written has means and nothing to test them with, so
it is refused by name rather than read as a cell with no evidence; report it again with
`run sweep --report --selection`. A verdict table with no per-case table beside it is refused the
same way; `run verdicts --resume-from` its trail writes a run that has one, reusing every case the
trail holds rather than asking the generator again. A run without its manifest is refused too:
nothing would say what it held constant, so nothing could say which other runs it may share a
cell with.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from bakeoff.adapters.parquet_result_sink import (
    MANIFEST_NAME,
    PER_QUERY_DIRECTORY,
    RETRIEVAL_DIRECTORY,
    VERDICT_DIRECTORY,
    VERDICT_PER_CASE_DIRECTORY,
)
from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX
from bakeoff.domain.decision_tables import RecordedArm, RecordedCell
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.result_rows import PER_CASE_COLUMN_BY_VERDICT_COLUMN
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.verdict_decision_tables import (
    PRIMARY_RANKING_METRIC_NAME,
    RecordedVerdictArm,
    RecordedVerdictCell,
)
from bakeoff.domain.verdict_step_comparison import VerdictStepArm, VerdictStepCase

_CELL_COLUMNS = frozenset({"corpus_id", "query_class", "rung_size", "arm_id", "config_hash"})
_COST_COLUMNS = frozenset(
    {
        "null_score_margin",
        "p50_latency_ms",
        "p95_latency_ms",
        "index_build_seconds",
        "index_size_bytes",
    }
)
"""Columns of the means table that are not a mean over queries, so have no per-query value."""


def read_recorded_cells(run_directory: Path) -> tuple[RecordedCell, ...]:
    retrieval = run_directory / RETRIEVAL_DIRECTORY
    if not retrieval.is_dir():
        raise InvalidConfigurationError(f"{run_directory} holds no retrieval tables")
    manifest = _read_manifest(run_directory / MANIFEST_NAME)
    return tuple(
        _recorded_cell(means_path, run_directory / PER_QUERY_DIRECTORY / means_path.name, manifest)
        for means_path in sorted(retrieval.glob("*.parquet"))
    )


def read_recorded_verdict_cells(run_directory: Path) -> tuple[RecordedVerdictCell, ...]:
    verdicts = run_directory / VERDICT_DIRECTORY
    if not verdicts.is_dir():
        raise InvalidConfigurationError(
            f"{run_directory} holds no verdict tables; `run verdicts` writes them, and a sweep's "
            "retrieval tables are read by `report tables`"
        )
    manifest = _read_manifest(run_directory / MANIFEST_NAME)
    trail = run_directory.parent / f"{manifest.run_id}{PROGRESS_SUFFIX}"
    return tuple(
        _recorded_verdict_cell(
            verdict_path,
            run_directory / VERDICT_PER_CASE_DIRECTORY / verdict_path.name,
            manifest,
            trail,
        )
        for verdict_path in sorted(verdicts.glob("*.parquet"))
    )


def _read_manifest(path: Path) -> RunManifest:
    """The manifest `parquet_result_sink` wrote, read back into the domain type it came from."""
    if not path.is_file():
        raise InvalidConfigurationError(
            f"{path.parent} holds no {MANIFEST_NAME}, so nothing says what its arms were measured "
            "under and it cannot be pooled with any other run"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as unreadable:
        raise InvalidConfigurationError(f"{path} is not JSON: {unreadable}") from unreadable
    if not isinstance(payload, dict):
        raise InvalidConfigurationError(f"{path} holds {type(payload).__name__}, not a manifest")
    swept = payload.get("swept_configuration_count_by_arm_id")
    if not isinstance(swept, dict) or not all(
        isinstance(count, int) and not isinstance(count, bool) for count in swept.values()
    ):
        raise InvalidConfigurationError(
            f"{path}: swept_configuration_count_by_arm_id is {swept!r}, not a count per arm"
        )
    try:
        started_at_utc = datetime.fromisoformat(_text(payload, "started_at_utc", path))
    except ValueError as unreadable:
        raise InvalidConfigurationError(f"{path}: started_at_utc {unreadable}") from unreadable
    return RunManifest(
        run_id=_text(payload, "run_id", path),
        config_hash=_text(payload, "config_hash", path),
        protocol_version=_text(payload, "protocol_version", path),
        corpus_manifest_hash=_text(payload, "corpus_manifest_hash", path),
        code_revision=_text(payload, "code_revision", path),
        lockfile_hash=_text(payload, "lockfile_hash", path),
        hardware_profile=_text(payload, "hardware_profile", path),
        started_at_utc=started_at_utc,
        swept_configuration_count_by_arm_id={str(arm_id): count for arm_id, count in swept.items()},
    )


def _text(payload: Mapping[str, object], name: str, path: Path) -> str:
    value = payload.get(name)
    if not isinstance(value, str):
        raise InvalidConfigurationError(f"{path}: {name} is {value!r}, not text")
    return value


def _recorded_cell(means_path: Path, per_query_path: Path, manifest: RunManifest) -> RecordedCell:
    if not per_query_path.is_file():
        raise InvalidConfigurationError(
            f"{means_path} has no per-query table beside it, so no difference in it can be "
            "tested; report the run again with `run sweep --report --selection`"
        )
    mean_rows = pq.read_table(means_path).to_pylist()
    query_rows = pq.read_table(per_query_path).to_pylist()
    first = mean_rows[0]
    return RecordedCell(
        corpus_id=str(first["corpus_id"]),
        query_class=QueryClass(str(first["query_class"])),
        rung_size=int(first["rung_size"]),
        arms=tuple(
            _recorded_arm(row, [query for query in query_rows if query["arm_id"] == row["arm_id"]])
            for row in mean_rows
        ),
        manifest=manifest,
    )


def _recorded_arm(
    mean_row: Mapping[str, object], query_rows: list[dict[str, object]]
) -> RecordedArm:
    metric_names = sorted(set(mean_row) - _CELL_COLUMNS - _COST_COLUMNS)
    return RecordedArm(
        arm_id=str(mean_row["arm_id"]),
        mean_by_metric_name={name: _number(mean_row[name]) for name in metric_names},
        p95_latency_ms=_number(mean_row["p95_latency_ms"]),
        index_build_seconds=_number(mean_row["index_build_seconds"]),
        value_by_query_id_by_metric_name={
            name: {str(row["query_id"]): _number(row[name]) for row in query_rows if name in row}
            for name in metric_names
        },
    )


def _recorded_verdict_cell(
    verdict_path: Path, per_case_path: Path, manifest: RunManifest, trail: Path
) -> RecordedVerdictCell:
    if not per_case_path.is_file():
        raise InvalidConfigurationError(
            f"{verdict_path} has no per-case table beside it, so no difference in it can be "
            f"tested; rerun `run verdicts` with `--resume-from {trail}`, which reuses the cases "
            "the run answered rather than asking the generator again"
        )
    verdict_rows = pq.read_table(verdict_path).to_pylist()
    case_rows_by_arm_id = _case_rows_by_arm_id(pq.read_table(per_case_path).to_pylist())
    first = verdict_rows[0]
    return RecordedVerdictCell(
        corpus_id=str(first["corpus_id"]),
        query_class=QueryClass(str(first["query_class"])),
        rung_size=int(first["rung_size"]),
        arms=tuple(
            _recorded_verdict_arm(
                row, case_rows_by_arm_id.get(str(row["arm_id"]), []), per_case_path
            )
            for row in verdict_rows
        ),
        manifest=manifest,
    )


def _recorded_verdict_arm(
    verdict_row: Mapping[str, object], case_rows: list[dict[str, object]], per_case_path: Path
) -> RecordedVerdictArm:
    arm_id = str(verdict_row["arm_id"])
    if not case_rows:
        raise InvalidConfigurationError(
            f"{per_case_path} holds no case {arm_id} answered, though the verdict table beside it "
            "reports the arm"
        )
    false_negative_column = PER_CASE_COLUMN_BY_VERDICT_COLUMN[PRIMARY_RANKING_METRIC_NAME]
    return RecordedVerdictArm(
        arm_id=arm_id,
        generator_model_version=str(verdict_row["generator_model_version"]),
        prompt_template_id=str(verdict_row["prompt_template_id"]),
        false_negative_rate=_number(verdict_row[PRIMARY_RANKING_METRIC_NAME]),
        missed_as_benign_rate=_number(verdict_row["missed_as_benign_rate"]),
        false_positive_rate=_number(verdict_row["false_positive_rate"]),
        unreadable_reply_rate=_number(verdict_row["unreadable_reply_rate"]),
        gated_correctness=_number(verdict_row["gated_correctness"]),
        tokens_per_case=_number(verdict_row["input_tokens_per_case"])
        + _number(verdict_row["output_tokens_per_case"]),
        p95_latency_ms=_number(verdict_row["p95_latency_ms"]),
        case_query_ids=frozenset(str(case["query_id"]) for case in case_rows),
        is_false_negative_by_query_id={
            str(case["query_id"]): _flag(case[false_negative_column])
            for case in case_rows
            if case[false_negative_column] is not None
        },
    )


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise InvalidConfigurationError(
            f"a per-case table holds {value!r} where a yes or no belongs"
        )
    return value


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidConfigurationError(f"a results table holds {value!r} where a number belongs")
    return float(value)


def read_verdict_step_arms(run_directory: Path) -> tuple[VerdictStepArm, ...]:
    """Every arm of every verdict cell the run holds, each as one variant of the verdict step.

    A run written before `malicious_probability` was recorded reads as having none, so its AUROC
    is reported as not available rather than refused.
    """
    verdicts = run_directory / VERDICT_DIRECTORY
    if not verdicts.is_dir():
        raise InvalidConfigurationError(f"{run_directory} holds no verdict tables")
    manifest = _read_manifest(run_directory / MANIFEST_NAME)
    arms: list[VerdictStepArm] = []
    for verdict_path in sorted(verdicts.glob("*.parquet")):
        per_case_path = run_directory / VERDICT_PER_CASE_DIRECTORY / verdict_path.name
        if not per_case_path.is_file():
            raise InvalidConfigurationError(f"{verdict_path} has no per-case table beside it")
        case_rows_by_arm_id = _case_rows_by_arm_id(pq.read_table(per_case_path).to_pylist())
        for row in pq.read_table(verdict_path).to_pylist():
            arm_id = str(row["arm_id"])
            arms.append(
                VerdictStepArm(
                    run_id=manifest.run_id,
                    arm_id=arm_id,
                    corpus_id=str(row["corpus_id"]),
                    query_class=QueryClass(str(row["query_class"])),
                    rung_size=int(row["rung_size"]),
                    generator_model_version=str(row["generator_model_version"]),
                    prompt_template_id=str(row["prompt_template_id"]),
                    false_negative_rate=_number(row["false_negative_rate"]),
                    false_positive_rate=_number(row["false_positive_rate"]),
                    unreadable_reply_rate=_number(row["unreadable_reply_rate"]),
                    tokens_per_case=_number(row["input_tokens_per_case"])
                    + _number(row["output_tokens_per_case"]),
                    p95_latency_ms=_number(row["p95_latency_ms"]),
                    cases=tuple(
                        _verdict_step_case(case) for case in case_rows_by_arm_id.get(arm_id, [])
                    ),
                )
            )
    return tuple(arms)


def _case_rows_by_arm_id(
    case_rows: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    by_arm_id: dict[str, list[dict[str, object]]] = {}
    for case in case_rows:
        by_arm_id.setdefault(str(case["arm_id"]), []).append(case)
    return by_arm_id


def _verdict_step_case(case: Mapping[str, object]) -> VerdictStepCase:
    is_false_negative = case["is_false_negative"]
    is_false_positive = case["is_false_positive"]
    if is_false_negative is not None:
        is_attack: bool | None = True
        is_verdict_correct: bool | None = not _flag(is_false_negative)
    elif is_false_positive is not None:
        is_attack = False
        is_verdict_correct = not _flag(is_false_positive)
    else:
        is_attack = is_verdict_correct = None
    probability = case.get("malicious_probability")
    return VerdictStepCase(
        query_id=str(case["query_id"]),
        is_attack=is_attack,
        is_verdict_correct=is_verdict_correct,
        has_answered=not _flag(case["has_abstained"]) and not _flag(case["is_unreadable_reply"]),
        malicious_probability=None if probability is None else _number(probability),
    )
