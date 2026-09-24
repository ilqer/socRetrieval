"""`bakeoff run sweep` end to end on the fixture corpus, with a real arm registered for the run.

The gate this file guards is the one the command exists for: selection reads the tuning split,
reporting reads the other, and nothing reaches the results table that selection did not close on.
A sweep resumed from a trail passes the same gate and closes, byte for byte, on what an
uninterrupted one would have.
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


def _second_runs_root(prepared: Mapping[str, Path]) -> Path:
    """Run identifiers are the second a run started, and a test starts two within one."""
    second_runs_root = prepared["runs_root"].parent / "second-runs"
    second_runs_root.mkdir(exist_ok=True)
    return second_runs_root


def _tables_of(runs_root: Path) -> dict[str, bytes]:
    """Every table the one run under this root committed, by its place in the run."""
    (run,) = (path for path in runs_root.iterdir() if path.is_dir())
    return {
        table.relative_to(run).as_posix(): table.read_bytes()
        for table in sorted(run.rglob("*.parquet"))
    }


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


def test_a_sweep_that_crashes_names_its_trail_and_a_rerun_resumes_from_it(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The plan mended and run again: the two configurations the crash left on the trail are the
    same measurements under the mended plan, so only reporting is measured."""
    crashing = tmp_path / "crashing.toml"
    crashing.write_text(
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n"
        "options = [{ window_size = 2 }, { window_size = 10 }, { window_size = -1 }]\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="crashes mid-sweep"):
        main(_sweep(prepared, crashing, "--report"))
    (trail,) = prepared["runs_root"].glob(f"*{PROGRESS_SUFFIX}")
    assert f"a rerun with --resume-from {trail}" in capsys.readouterr().err
    second_runs_root = _second_runs_root(prepared)

    resumed = _sweep(
        prepared, plan_path, "--report", "--json",
        "--resume-from", str(trail), "--runs-root", str(second_runs_root),
    )  # fmt: skip
    assert main(resumed) == 0

    assert f"2 configurations reused from {trail}, 1 measured" in capsys.readouterr().err
    assert [line["is_reused"] for line in _progress_lines(second_runs_root)] == [True, True, False]
    assert "per_query/fixture__POINT_LOOKUP__36.parquet" in _tables_of(second_runs_root)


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


def test_a_closed_selection_read_back_is_reported_again_without_selecting(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Adds a table the first report did not write, or survives a crash in reporting, without
    redoing hours of selection: the same winners read the reporting split, and nothing else."""
    assert main(_sweep(prepared, plan_path, "--json")) == 0
    selection = tmp_path / "selection.json"
    selection.write_text(capsys.readouterr().out, encoding="utf-8")
    second_runs_root = tmp_path / "second-runs"
    second_runs_root.mkdir()

    assert (
        main(
            _sweep(
                prepared,
                plan_path,
                "--report",
                "--json",
                "--selection",
                str(selection),
                "--runs-root",
                str(second_runs_root),
            )
        )
        == 0
    )

    reported = json.loads(capsys.readouterr().out)
    assert reported["reported"] is True
    assert reported["selected"] == json.loads(selection.read_text(encoding="utf-8"))["selected"]
    assert [line["split_role"] for line in _progress_lines(second_runs_root)] == ["reporting"]
    (run,) = (path for path in second_runs_root.iterdir() if path.is_dir())
    assert (run / "per_query" / "fixture__POINT_LOOKUP__36.parquet").is_file()


def _selected_to(
    prepared: Mapping[str, Path],
    plan_path: Path,
    capsys: pytest.CaptureFixture[str],
    destination: Path,
) -> dict[str, object]:
    """Selects, writes what `--json` printed to `destination`, and returns it."""
    assert main(_sweep(prepared, plan_path, "--json")) == 0
    printed = capsys.readouterr().out
    destination.write_text(printed, encoding="utf-8")
    document: dict[str, object] = json.loads(printed)
    return document


def _report_again(
    prepared: Mapping[str, Path], plan_path: Path, selection: Path, *extra: str
) -> list[str]:
    """A second report goes to a runs root of its own: run identifiers are the second a run
    started, and a test starts both within one."""
    second_runs_root = prepared["runs_root"].parent / "second-runs"
    second_runs_root.mkdir(exist_ok=True)
    return _sweep(
        prepared,
        plan_path,
        "--report",
        "--json",
        "--selection",
        str(selection),
        "--runs-root",
        str(second_runs_root),
        *extra,
    )


def test_a_selection_records_the_corpus_plan_and_split_it_was_closed_on(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    selected = _selected_to(prepared, plan_path, capsys, tmp_path / "selection.json")

    assert selected["corpus_id"] == "fixture"
    assert len(str(selected["plan_digest"])) == 64
    assert len(str(selected["split_digest"])) == 64


def test_a_plan_reworded_but_not_changed_keeps_its_selection(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The digest is of the parsed plan, so a comment or a reformatted table is the same plan."""
    selection = tmp_path / "selection.json"
    _selected_to(prepared, plan_path, capsys, selection)
    reworded = tmp_path / "reworded.toml"
    reworded.write_text(
        "# the same plan, said differently\n"
        'rung_sizes = [ 36 ]\ncorpus_id = "fixture"\nquery_classes = ["POINT_LOOKUP"]\n\n'
        f'[[arms]]\narm_id = "{ARM_ID}"\n'
        "options = [\n  { window_size = 2 },\n  { window_size = 10 },\n]\n",
        encoding="utf-8",
    )

    assert main(_report_again(prepared, reworded, selection)) == 0


def test_a_selection_closed_on_another_plan_is_refused(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A plan offering other configurations is another sweep: its winner was never among them."""
    selection = tmp_path / "selection.json"
    _selected_to(prepared, plan_path, capsys, selection)
    changed = tmp_path / "changed.toml"
    changed.write_text(
        plan_path.read_text(encoding="utf-8").replace("window_size = 10", "window_size = 12"),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as refused:
        main(_report_again(prepared, changed, selection))

    assert refused.value.code == 2
    assert "plan_digest" in capsys.readouterr().err


@pytest.mark.parametrize(("key", "value"), [("split_digest", "0" * 64), ("corpus_id", "ait_lds")])
def test_a_selection_closed_on_another_split_or_corpus_is_refused(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: str,
) -> None:
    selection = tmp_path / "selection.json"
    selected = _selected_to(prepared, plan_path, capsys, selection)
    selection.write_text(json.dumps(selected | {key: value}), encoding="utf-8")

    with pytest.raises(SystemExit) as refused:
        main(_report_again(prepared, plan_path, selection))

    assert refused.value.code == 2
    assert f"{key} {value}" in capsys.readouterr().err


def test_an_unpinned_selection_is_reported_only_when_asked_and_stays_unpinned(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A selection printed before the pin existed: read with the flag, said so on stderr, and
    never pinned on the way out, because nothing proves which plan and split it was closed on."""
    selection = tmp_path / "selection.json"
    selected = _selected_to(prepared, plan_path, capsys, selection)
    selection.write_text(
        json.dumps({"reported": False, "selected": selected["selected"]}), encoding="utf-8"
    )

    with pytest.raises(SystemExit) as refused:
        main(_report_again(prepared, plan_path, selection))
    assert refused.value.code == 2
    assert "records no corpus_id, plan_digest, split_digest" in capsys.readouterr().err

    assert main(_report_again(prepared, plan_path, selection, "--allow-unpinned-selection")) == 0
    captured = capsys.readouterr()
    assert "--allow-unpinned-selection" in captured.err
    reported = json.loads(captured.out)
    assert reported["reported"] is True
    assert not {"corpus_id", "plan_digest", "split_digest"} & set(reported)


def test_a_selection_file_without_report_is_refused(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text('{"reported": false, "selected": []}', encoding="utf-8")

    with pytest.raises(SystemExit) as refused:
        main(_sweep(prepared, plan_path, "--selection", str(selection)))

    assert refused.value.code == 2
    assert "--report" in capsys.readouterr().err


def test_a_sweep_resumed_from_half_its_trail_selects_and_reports_byte_for_byte_the_same(
    prepared: Mapping[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Five configurations, the trail cut after three and mid-line through the fourth, as a crash
    cuts it. The resumed sweep reuses the three whole lines and measures everything else."""
    plan = tmp_path / "five_configurations.toml"
    plan.write_text(
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n"
        "options = [{ window_size = 1 }, { window_size = 2 }, { window_size = 5 }, "
        "{ window_size = 10 }, { window_size = 50 }]\n",
        encoding="utf-8",
    )
    assert main(_sweep(prepared, plan, "--report", "--json")) == 0
    uninterrupted = capsys.readouterr().out
    (trail,) = prepared["runs_root"].glob(f"*{PROGRESS_SUFFIX}")
    lines = trail.read_text(encoding="utf-8").splitlines(keepends=True)
    cut = tmp_path / f"cut{PROGRESS_SUFFIX}"
    cut.write_text("".join(lines[:3]) + lines[3][:60], encoding="utf-8", newline="\n")
    second_runs_root = _second_runs_root(prepared)

    resumed = _sweep(
        prepared, plan, "--report", "--json",
        "--resume-from", str(cut), "--runs-root", str(second_runs_root),
    )  # fmt: skip
    assert main(resumed) == 0

    captured = capsys.readouterr()
    assert captured.out == uninterrupted
    assert _tables_of(second_runs_root) == _tables_of(prepared["runs_root"])
    assert f"3 configurations reused from {cut}, 3 measured" in captured.err
    assert [
        (line["split_role"], line["is_reused"]) for line in _progress_lines(second_runs_root)
    ] == [("tuning", True)] * 3 + [("tuning", False)] * 2 + [("reporting", False)]


def test_resuming_while_reporting_a_closed_selection_again_is_refused(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--selection` measures nothing on the tuning split, which is all a trail can give back."""
    selection = tmp_path / "selection.json"
    _selected_to(prepared, plan_path, capsys, selection)
    (trail,) = prepared["runs_root"].glob(f"*{PROGRESS_SUFFIX}")

    with pytest.raises(SystemExit) as refused:
        main(_report_again(prepared, plan_path, selection, "--resume-from", str(trail)))

    assert refused.value.code == 2
    assert "--resume-from reuses what selection measured" in capsys.readouterr().err


def test_a_trail_written_before_trails_named_the_cell_digest_is_refused(
    prepared: Mapping[str, Path],
    plan_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Nothing on such a trail says which queries a measurement read, so none of it is reused,
    and saying so up front beats a sweep that quietly measures everything again."""
    assert main(_sweep(prepared, plan_path)) == 0
    older = tmp_path / f"older{PROGRESS_SUFFIX}"
    older.write_text(
        "".join(
            json.dumps({key: value for key, value in line.items() if key != "cell_digest"}) + "\n"
            for line in _progress_lines(prepared["runs_root"])
        ),
        encoding="utf-8",
        newline="\n",
    )
    capsys.readouterr()

    with pytest.raises(SystemExit) as refused:
        main(_sweep(prepared, plan_path, "--resume-from", str(older)))

    assert refused.value.code == 2
    assert "cannot be resumed from" in capsys.readouterr().err
