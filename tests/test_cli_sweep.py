"""`bakeoff run sweep` end to end on the fixture corpus, with a real arm registered for the run.

The gate this file guards is the one the command exists for: selection reads the tuning split,
reporting reads the other, and nothing reaches the results table that selection did not close on.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX
from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.entrypoints.cli import main

RUNGS = "12,24,36"
ARM_ID = "c3_recency"


class RecencyArm:
    """The time-proximity shortcut baseline, in the smallest form that is still honest.

    Ranks the slice by how close each event is to the query's anchor, nearest first. Its one
    option is how many events it will return at all, which is enough for a sweep to have
    something to choose between.
    """

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        self._store = dependencies.event_store
        window = options.get("window_size", 100)
        self._window_size = window if isinstance(window, int) else 100
        self._events: tuple[NormalizedEvent, ...] = ()

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        if self._window_size < 0:
            raise RuntimeError("a negative window stands in for an arm that crashes mid-sweep")
        self._events = tuple(self._store.read(corpus_slice))
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=1)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        anchor = query.anchor.timestamp_utc
        nearest = sorted(
            self._events,
            key=lambda event: (abs((event.timestamp_utc - anchor).total_seconds()), event.event_id),
        )[: min(depth, self._window_size)]
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(
                    event_id=event.event_id,
                    rendered_text=event.message,
                    score=1.0 / rank,
                    rank=rank,
                )
                for rank, event in enumerate(nearest, start=1)
            ),
            retrieval_latency_ms=0.5,
            config_hash="test",
        )


@pytest.fixture(autouse=True)
def no_ambient_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAKEOFF_DATA_ROOT", raising=False)


@pytest.fixture(autouse=True)
def recency_arm(empty_arm_registry: None) -> None:  # noqa: ARG001 - clears the registry
    @register_arm(ARM_ID)
    def build(dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> RecencyArm:
        return RecencyArm(dependencies, options)


@pytest.fixture
def queries_path(fixture_root: Path) -> Path:
    return fixture_root / "queries" / "fixture_queries.jsonl"


@pytest.fixture
def plan_path(tmp_path: Path) -> Path:
    plan = tmp_path / "sweep.toml"
    plan.write_text(
        "corpus_id = 'fixture'\n"
        # The largest fixture rung: two of the five point lookups are authored from rung 36, and
        # a sweep below that has nowhere to put them.
        "rung_sizes = [36]\n"
        "query_classes = ['POINT_LOOKUP']\n\n"
        "[[arms]]\n"
        f"arm_id = '{ARM_ID}'\n"
        "options = [{ window_size = 2 }, { window_size = 10 }]\n",
        encoding="utf-8",
    )
    return plan


@pytest.fixture
def prepared(tmp_path: Path, fixture_root: Path, queries_path: Path) -> Mapping[str, Path]:
    """A built store and a drawn split: everything a sweep needs before it can run."""
    store_root = tmp_path / "events"
    store_root.mkdir()
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    split_path = tmp_path / "split.json"
    assert main(["corpus", "build", *_shared(fixture_root, store_root, queries_path)]) == 0
    assert main(["gold", "split", "--queries", str(queries_path), "--output", str(split_path)]) == 0
    return {
        "store_root": store_root,
        "runs_root": runs_root,
        "split": split_path,
        "data_root": fixture_root,
        "queries": queries_path,
    }


def _shared(fixture_root: Path, store_root: Path, queries: Path) -> list[str]:
    return [
        "--corpus",
        "fixture",
        "--data-root",
        str(fixture_root),
        "--store-root",
        str(store_root),
        "--rungs",
        RUNGS,
        "--queries",
        str(queries),
    ]


def _sweep(prepared: Mapping[str, Path], plan_path: Path, *extra: str) -> list[str]:
    return [
        "run",
        "sweep",
        *_shared(prepared["data_root"], prepared["store_root"], prepared["queries"]),
        "--plan",
        str(plan_path),
        "--split",
        str(prepared["split"]),
        "--runs-root",
        str(prepared["runs_root"]),
        *extra,
    ]


def _progress_lines(runs_root: Path) -> list[dict[str, object]]:
    (trail,) = runs_root.glob(f"*{PROGRESS_SUFFIX}")
    return [json.loads(line) for line in trail.read_text(encoding="utf-8").splitlines()]


def test_selecting_reports_one_configuration_per_arm_and_writes_no_results_table(
    prepared: Mapping[str, Path], plan_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_sweep(prepared, plan_path, "--json")) == 0

    selected = json.loads(capsys.readouterr().out)
    assert selected["reported"] is False
    assert len(selected["selected"]) == 1
    assert selected["selected"][0]["arm_id"] == ARM_ID
    assert selected["selected"][0]["swept_configuration_count"] == 2
    assert selected["selected"][0]["selection_metric"] == "mrr"
    assert [path for path in prepared["runs_root"].iterdir() if path.is_dir()] == []


def test_every_configuration_measured_is_in_the_trail_and_narrated_on_stderr(
    prepared: Mapping[str, Path], plan_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_sweep(prepared, plan_path, "--report", "--json")) == 0

    captured = capsys.readouterr()
    json.loads(captured.out)  # stdout stays the selection alone, which the pipeline parses
    lines = _progress_lines(prepared["runs_root"])
    assert [(line["split_role"], line["measured_count"]) for line in lines] == [
        ("tuning", 1),
        ("tuning", 2),
        ("reporting", 1),
    ]
    assert [line["arm_options"] for line in lines[:2]] == [{"window_size": 2}, {"window_size": 10}]
    assert "tuning 2/2  fixture/POINT_LOOKUP/36" in captured.err
    assert "reporting 1/1" in captured.err


def test_a_sweep_that_crashes_keeps_every_configuration_it_finished_on_disk(
    prepared: Mapping[str, Path], tmp_path: Path
) -> None:
    crashing = tmp_path / "crashing.toml"
    crashing.write_text(
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n"
        "options = [{ window_size = 2 }, { window_size = 10 }, { window_size = -1 }]\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="crashes mid-sweep"):
        main(_sweep(prepared, crashing, "--report"))

    lines = _progress_lines(prepared["runs_root"])
    assert [line["arm_options"] for line in lines] == [{"window_size": 2}, {"window_size": 10}]
    assert {(line["measured_count"], line["planned_count"]) for line in lines} == {(1, 3), (2, 3)}
    assert [path for path in prepared["runs_root"].iterdir() if path.is_dir()] == []


def test_reporting_writes_one_table_for_the_cell_and_a_manifest_that_says_what_was_swept(
    prepared: Mapping[str, Path], plan_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_sweep(prepared, plan_path, "--report", "--json")) == 0
    capsys.readouterr()

    (run,) = (path for path in prepared["runs_root"].iterdir() if path.is_dir())
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["swept_configuration_count_by_arm_id"] == {ARM_ID: 2}
    assert [path.name for path in (run / "retrieval").iterdir()] == [
        "fixture__POINT_LOOKUP__36.parquet"
    ]


def test_a_plan_for_another_corpus_is_refused_rather_than_run_against_this_one(
    prepared: Mapping[str, Path], tmp_path: Path
) -> None:
    elsewhere = tmp_path / "elsewhere.toml"
    elsewhere.write_text(
        "corpus_id = 'ait_lds'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as refused:
        main(_sweep(prepared, elsewhere))

    assert refused.value.code == 2
