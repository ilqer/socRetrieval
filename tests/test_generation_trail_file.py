"""The generation trail on disk: every case is there the moment `record_generated` returns, and
reads back as exactly the case that was written.

A run that dies is resumed from this file, so a line still sitting in a buffer when the process
went down is a case the trail never had, and a case that reads back differently from how it was
written is a reply scored against the wrong verdict.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.generation_trail_file import GenerationTrailFile, read_generation_trail
from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.domain.errors import InvalidConfigurationError, SliceAlreadyWrittenError
from bakeoff.domain.verdict_scoring import GeneratedCase, abstention_for_an_unreadable_reply
from bakeoff.domain.verdicts import GenerationResult, Verdict, VerdictClassification

RUN_ID = "run-20260924T010000Z"
ARM_CELL_ID = "ait_lds/POINT_LOOKUP/1000/a1_bm25"


def case_of(query_id: str, answered_count: int) -> GeneratedCase:
    return GeneratedCase(
        arm_cell_id=ARM_CELL_ID,
        config_hash="c" * 64,
        prompt_digest="d" * 64,
        generation=GenerationResult(
            query_id=query_id,
            verdict=Verdict(
                classification=VerdictClassification.MALICIOUS,
                confidence=0.75,
                cited_event_ids=("host/auth.log:19", "host/auth.log:20"),
                answer_set=("admin",),
                rationale="two failed logins, then one that worked",
                has_abstained=False,
            ),
            input_token_count=1800,
            output_token_count=220,
            generation_latency_ms=1432.5,
            provider="local-server",
            model_version="qwen3-8b",
        ),
        is_unreadable_reply=False,
        answered_count=answered_count,
        planned_count=2,
    )


def unreadable_case_of(query_id: str) -> GeneratedCase:
    return GeneratedCase(
        arm_cell_id=ARM_CELL_ID,
        config_hash="c" * 64,
        prompt_digest="e" * 64,
        generation=abstention_for_an_unreadable_reply(
            query_id,
            "the reply holds no JSON object",
            input_token_count=1750,
            output_token_count=0,
            generation_latency_ms=5100.0,
            provider="local-server",
            model_version="qwen3-8b",
        ),
        is_unreadable_reply=True,
        answered_count=2,
        planned_count=2,
    )


def test_each_case_is_on_disk_before_the_next_one_is_asked(tmp_path: Path) -> None:
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())

    trail.record_generated(case_of("PL-0001", 1))
    after_first = read_generation_trail(trail.path)
    trail.record_generated(case_of("PL-0002", 2))

    assert trail.path == tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}"
    assert [case.query_id for case in after_first] == ["PL-0001"]
    assert [case.query_id for case in read_generation_trail(trail.path)] == ["PL-0001", "PL-0002"]


def test_a_case_reads_back_as_exactly_the_case_that_was_written(tmp_path: Path) -> None:
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    written = (case_of("PL-0001", 1), unreadable_case_of("PL-0002"))

    for case in written:
        trail.record_generated(case)

    assert read_generation_trail(trail.path) == written


def test_a_malicious_probability_reads_back_as_written(tmp_path: Path) -> None:
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    case = case_of("PL-0001", 1)
    written = replace(case, generation=replace(case.generation, malicious_probability=0.27))

    trail.record_generated(written)

    assert read_generation_trail(trail.path) == (written,)


def test_a_trail_written_before_the_malicious_probability_reads_as_having_none(
    tmp_path: Path,
) -> None:
    """A run resumed from a trail kept before the column existed still reuses every case."""
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    trail.record_generated(case_of("PL-0001", 1))
    record = json.loads(trail.path.read_text(encoding="utf-8"))
    del record["malicious_probability"]
    trail.path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert read_generation_trail(trail.path) == (case_of("PL-0001", 1),)


def test_each_case_is_narrated_as_one_line(tmp_path: Path) -> None:
    narration = io.StringIO()
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), narration)

    trail.record_generated(case_of("PL-0001", 1))
    trail.record_generated(unreadable_case_of("PL-0002"))

    assert narration.getvalue().splitlines() == [
        f"answered 1/2  {ARM_CELL_ID}  PL-0001  malicious  1432 ms",
        f"answered 2/2  {ARM_CELL_ID}  PL-0002  unreadable reply  5100 ms",
    ]


def test_a_trail_that_already_exists_is_never_appended_to(tmp_path: Path) -> None:
    (tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}").write_text("", encoding="utf-8")

    with pytest.raises(SliceAlreadyWrittenError):
        GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())


def test_a_line_the_run_died_while_writing_is_not_a_case(tmp_path: Path) -> None:
    """Every record ends with a newline, so a last line without one was cut off mid-write; its
    case is generated again rather than read from half a record."""
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    trail.record_generated(case_of("PL-0001", 1))
    with trail.path.open("a", encoding="utf-8") as handle:
        handle.write('{"arm_cell_id": "ait_lds/POINT_LO')

    assert [case.query_id for case in read_generation_trail(trail.path)] == ["PL-0001"]


def test_a_line_that_cannot_be_read_refuses_the_whole_trail(tmp_path: Path) -> None:
    trail = GenerationTrailFile(tmp_path, RUN_ID, SystemClock(), io.StringIO())
    trail.record_generated(case_of("PL-0001", 1))
    record = json.loads(trail.path.read_text(encoding="utf-8"))
    record["verdict"]["classification"] = "suspicious"
    with trail.path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record) + "\n")

    with pytest.raises(InvalidConfigurationError, match=f"{PROGRESS_SUFFIX}:2"):
        read_generation_trail(trail.path)


def test_a_sweep_trail_is_not_mistaken_for_a_generation_trail(tmp_path: Path) -> None:
    sweep_trail = tmp_path / f"{RUN_ID}{PROGRESS_SUFFIX}"
    sweep_trail.write_text(
        json.dumps({"arm_id": "a1_bm25", "split_role": "tuning", "mrr": 0.5}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(InvalidConfigurationError, match="not a generation trail"):
        read_generation_trail(sweep_trail)
