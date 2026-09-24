"""`bakeoff run controls` end to end on the fixture corpus.

The fixture's POINT_LOOKUP reporting cases at rung 36 are PL-0001 and PL-0004 (the attacker's
failed logins at 09:47:02), PL-0002 (null) and PL-0003 (dave's and carol's sudo). C1 is the fake
classifier, since the real forest is an extra the suite never installs. It judges both attack
cases by the windows that opened before 09:47:02, none of them an attack, so it misses both: the
attack windows after them are exactly what it is never fitted on. The fixture has no IDS, so C2
names Suricata and fires on nothing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.control_registry import ControlDependencies
from bakeoff.application.ports import EventStore
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.entrypoints import control_commands, verdict_commands
from bakeoff.entrypoints.cli import main
from bakeoff.entrypoints.compose import Composition, control_dependencies
from fake_classifier import FakeClassifier
from fake_generator import FakeGenerator
from fake_token_counter import FakeTokenCounter

TABLE = "fixture__POINT_LOOKUP__36.parquet"
REPORTING_LOOKUPS = ["PL-0001", "PL-0002", "PL-0003", "PL-0004"]
CONTROLS_PLAN = """corpus_id = 'fixture'
rung_sizes = [36]
query_classes = ['POINT_LOOKUP']

[[arms]]
arm_id = 'c1_classical'

[[arms]]
arm_id = 'c2_rules_floor'
options = [{ alert_source_systems = ['suricata'] }]
"""
WITHOUT_RANKED_LIST = "a0_long_context"


def with_the_fake_classifier(
    composition: Composition, event_store: EventStore
) -> ControlDependencies:
    return replace(control_dependencies(composition, event_store), new_classifier=FakeClassifier)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAKEOFF_DATA_ROOT", raising=False)
    monkeypatch.setattr(control_commands, "control_dependencies", with_the_fake_classifier)


@dataclass(frozen=True, slots=True)
class Prepared:
    """A built store, a drawn split and a plan naming both controls."""

    tmp_path: Path
    corpus: tuple[str, ...]
    split: Path
    plan: Path

    def controls(self, runs_root: Path, *extra: str, plan: Path | None = None) -> list[str]:
        runs_root.mkdir(exist_ok=True)
        return [
            "run", "controls", *self.corpus, "--plan", str(plan or self.plan),
            "--split", str(self.split), "--runs-root", str(runs_root), *extra,
        ]  # fmt: skip

    def plan_file(self, name: str, text: str) -> Path:
        path = self.tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path


@pytest.fixture
def prepared(tmp_path: Path, fixture_root: Path, capsys: pytest.CaptureFixture[str]) -> Prepared:
    queries = fixture_root / "queries" / "fixture_queries.jsonl"
    store_root = tmp_path / "events"
    store_root.mkdir()
    split = tmp_path / "split.json"
    corpus = (
        "--corpus", "fixture", "--data-root", str(fixture_root),
        "--store-root", str(store_root), "--rungs", "12,24,36", "--queries", str(queries),
    )  # fmt: skip
    assert main(["corpus", "build", *corpus]) == 0
    assert main(["gold", "split", "--queries", str(queries), "--output", str(split)]) == 0
    capsys.readouterr()
    plan = tmp_path / "controls.toml"
    plan.write_text(CONTROLS_PLAN, encoding="utf-8")
    return Prepared(tmp_path, corpus, split, plan)


def committed_run(runs_root: Path) -> Path:
    (run,) = [path for path in runs_root.iterdir() if path.is_dir()]
    return run


def rows_of(run: Path, directory: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = pq.read_table(run / directory / TABLE).to_pylist()
    return rows


def test_both_controls_answer_the_reporting_cases_into_the_mode_e_tables(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_root = prepared.tmp_path / "runs"

    assert main(prepared.controls(runs_root)) == 0

    run = committed_run(runs_root)
    verdicts = {str(row["arm_id"]): row for row in rows_of(run, "verdict")}
    assert sorted(verdicts) == ["c1_classical", "c2_rules_floor"]
    assert verdicts["c1_classical"]["generator_model_version"] == "c1_classical:fake-nearest-window"
    assert verdicts["c2_rules_floor"]["generator_model_version"] == "c2_rules_floor:suricata"
    for control_id in verdicts:
        row = verdicts[control_id]
        assert (row["false_negative_rate"], row["false_positive_rate"]) == (1.0, 0.0)
    per_case = rows_of(run, "verdict_per_case")
    for control_id in verdicts:
        cases = sorted(str(row["query_id"]) for row in per_case if row["arm_id"] == control_id)
        assert cases == REPORTING_LOOKUPS
    assert (run / "manifest.json").is_file()
    out = capsys.readouterr().out
    assert "fixture/POINT_LOOKUP/36/c1_classical: shortcut check flags " in out
    assert (
        "fixture/POINT_LOOKUP/36/c2_rules_floor: the rung holds 0 alert(s) from suricata, "
        "so no rule fires on any case here"
    ) in out
    assert out.rstrip().endswith("2 control-cells scored on 8 cases")


def test_cases_per_cell_draws_the_controls_the_subset_it_draws_the_arms(
    prepared: Prepared,
) -> None:
    runs_root = prepared.tmp_path / "runs"

    assert main(prepared.controls(runs_root, "--cases-per-cell", "3")) == 0

    per_case = rows_of(committed_run(runs_root), "verdict_per_case")
    assert len(per_case) == 6


def test_an_arm_in_a_controls_plan_is_refused(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = prepared.plan_file("mixed.toml", CONTROLS_PLAN + "\n[[arms]]\narm_id = 'a1_bm25'\n")
    runs_root = prepared.tmp_path / "runs"

    with pytest.raises(SystemExit) as refused:
        main(prepared.controls(runs_root, plan=plan))

    assert refused.value.code == 2
    assert "a1_bm25" in capsys.readouterr().err
    assert list(runs_root.iterdir()) == []


def test_a_rules_floor_that_cannot_name_the_corpus_s_ids_is_refused(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    unnamed = CONTROLS_PLAN.replace("options = [{ alert_source_systems = ['suricata'] }]\n", "")
    plan = prepared.plan_file("unnamed.toml", unnamed)

    with pytest.raises(SystemExit) as refused:
        main(prepared.controls(prepared.tmp_path / "runs", plan=plan))

    assert refused.value.code == 2
    assert "alert_source_systems" in capsys.readouterr().err


class _WholeRungArm:
    """Hands over the rung in time order, standing in for an arm whose rows the controls join."""

    def __init__(
        self, dependencies: ArmDependencies, _options: Mapping[str, ProtocolValue]
    ) -> None:
        self._store = dependencies.event_store
        self._events: tuple[NormalizedEvent, ...] = ()

    @property
    def arm_id(self) -> str:
        return WITHOUT_RANKED_LIST

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        self._events = tuple(self._store.read(corpus_slice))
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=1)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=WITHOUT_RANKED_LIST,
            evidence=tuple(
                RetrievedEvidence(event.event_id, event.message, 1.0, rank)
                for rank, event in enumerate(self._events[:depth], start=1)
            ),
            retrieval_latency_ms=1.0,
            config_hash="test",
        )


@pytest.mark.usefixtures("empty_arm_registry")
def test_a_control_s_tables_have_the_columns_and_cases_of_a_verdict_run_s(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What lets a mode-E report put a control beside the arms of its cell: the same columns,
    the same cases, and manifests that hold the same settings constant."""
    register_arm(WITHOUT_RANKED_LIST)(_WholeRungArm)
    monkeypatch.setattr(verdict_commands, "new_token_counter", lambda _model_id: FakeTokenCounter())
    monkeypatch.setattr(verdict_commands, "new_generator", lambda *_arguments: FakeGenerator())
    arm_plan = prepared.plan_file(
        "mode_e.toml",
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{WITHOUT_RANKED_LIST}'\n",
    )
    verdict_runs_root = prepared.tmp_path / "verdict-runs"
    verdict_runs_root.mkdir()
    verdicts = [
        "run", "verdicts", *prepared.corpus, "--plan", str(arm_plan), "--split",
        str(prepared.split), "--generator", "local-server", "--generator-model", "qwen3-8b",
        "--tokenizer-model", "fake", "--runs-root", str(verdict_runs_root),
        "--cases-per-cell", "3",
    ]  # fmt: skip
    control_runs_root = prepared.tmp_path / "control-runs"

    assert main(verdicts) == 0
    assert main(prepared.controls(control_runs_root, "--cases-per-cell", "3")) == 0

    arm_run = committed_run(verdict_runs_root)
    control_run = committed_run(control_runs_root)
    for directory in ("verdict", "verdict_per_case"):
        arm_columns = pq.read_schema(arm_run / directory / TABLE).names
        assert pq.read_schema(control_run / directory / TABLE).names == arm_columns
    arm_cases = sorted(str(row["query_id"]) for row in rows_of(arm_run, "verdict_per_case"))
    for control_id in ("c1_classical", "c2_rules_floor"):
        control_cases = sorted(
            str(row["query_id"])
            for row in rows_of(control_run, "verdict_per_case")
            if row["arm_id"] == control_id
        )
        assert control_cases == arm_cases
    held_constant = ("config_hash", "protocol_version", "corpus_manifest_hash", "lockfile_hash")
    arm_manifest = json.loads((arm_run / "manifest.json").read_text(encoding="utf-8"))
    control_manifest = json.loads((control_run / "manifest.json").read_text(encoding="utf-8"))
    assert {name: control_manifest[name] for name in held_constant} == {
        name: arm_manifest[name] for name in held_constant
    }
