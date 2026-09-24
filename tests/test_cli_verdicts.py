"""`bakeoff run verdicts` end to end on the fixture corpus.

Through the manual transcript path, the first run writes every prompt and exits 3 with nothing
committed; replies are pasted; the second run reads them and commits the verdict tables. Through a
served generator, stood in for by `FakeGenerator`, every case reaches the trail as it is answered,
and a run the server walked out on resumes from it. The tokeniser is the word-counting fake,
because the real one is a model download the suite never makes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from bakeoff.adapters.agent_bm25_arm import build_agent_bm25_arm
from bakeoff.adapters.notes_then_verdict_generator import NotesThenVerdictGenerator
from bakeoff.adapters.sweep_progress_file import PROGRESS_SUFFIX
from bakeoff.application.arm_registry import ArmDependencies, ArmFactory, register_arm
from bakeoff.domain.errors import GeneratorUnavailableError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.prompts import Prompt
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.domain.verdicts import GenerationResult
from bakeoff.entrypoints import verdict_commands
from bakeoff.entrypoints.cli import main
from bakeoff.entrypoints.compose import (
    LOCAL_SERVER,
    MANUAL_TRANSCRIPT,
    Composition,
    GeneratorChoice,
    arm_dependencies,
    new_generator,
)
from completion_server import CompletionServer
from fake_agent_model import COST_PER_CALL, FakeAgentModel
from fake_generator import FakeGenerator
from fake_token_counter import FakeTokenCounter
from query_builders import make_query

ARM_ID = "a1_everything"
WITHOUT_RANKED_LIST = "a0_long_context"
AGENT_ARM_ID = "a6_agent_bm25"
TABLE = "fixture__POINT_LOOKUP__36.parquet"
ABSTAIN = json.dumps(
    {
        "classification": "benign",
        "confidence": 0.1,
        "cited_event_ids": [],
        "answer_set": [],
        "rationale": "not enough to go on",
        "has_abstained": True,
    }
)


def everything_arm(arm_id: str) -> ArmFactory:
    """Hands over the rung in time order, cut at depth."""

    class EverythingArm:
        def __init__(
            self, dependencies: ArmDependencies, _options: Mapping[str, ProtocolValue]
        ) -> None:
            self._store = dependencies.event_store
            self._events: tuple[NormalizedEvent, ...] = ()

        @property
        def arm_id(self) -> str:
            return arm_id

        def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
            self._events = tuple(self._store.read(corpus_slice))
            return IndexStatistics(
                document_count=len(self._events), build_seconds=0.0, size_bytes=1
            )

        def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
            return RetrievalResult(
                query_id=query.query_id,
                arm_id=arm_id,
                evidence=tuple(
                    RetrievedEvidence(event.event_id, event.message, 1.0, rank)
                    for rank, event in enumerate(self._events[:depth], start=1)
                ),
                retrieval_latency_ms=1.0,
                config_hash="test",
            )

    return EverythingArm


class LeavingGenerator(FakeGenerator):
    """The fake's replies until the server walks out, after a given number of answers."""

    def __init__(self, answers_before_leaving: int | None = None) -> None:
        super().__init__()
        self._answers_before_leaving = answers_before_leaving

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        leaving = self._answers_before_leaving
        if leaving is not None and len(self.prompts) >= leaving:
            raise GeneratorUnavailableError("http://127.0.0.1:8080: no completion")
        return super().generate(query, prompt)


@pytest.fixture(autouse=True)
def isolated(empty_arm_registry: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ARG001
    monkeypatch.delenv("BAKEOFF_DATA_ROOT", raising=False)
    monkeypatch.setattr(verdict_commands, "new_token_counter", lambda _model_id: FakeTokenCounter())
    register_arm(ARM_ID)(everything_arm(ARM_ID))
    register_arm(WITHOUT_RANKED_LIST)(everything_arm(WITHOUT_RANKED_LIST))


def served_by(monkeypatch: pytest.MonkeyPatch, generator: FakeGenerator) -> FakeGenerator:
    """`--generator local-server`, answered by the fake rather than by a server."""
    monkeypatch.setattr(verdict_commands, "new_generator", lambda *_arguments: generator)
    return generator


@dataclass(frozen=True, slots=True)
class Prepared:
    """A built store, a drawn split, a mode-R plan and the selection `run sweep --json` closed."""

    tmp_path: Path
    corpus: tuple[str, ...]
    runs_root: Path
    split: Path
    plan: Path
    selection: Path

    def verdicts(self, *extra: str, plan: Path | None = None) -> list[str]:
        return [
            "run", "verdicts", *self.corpus, "--plan", str(plan or self.plan),
            "--split", str(self.split), "--generator-model", "qwen3-8b",
            "--tokenizer-model", "fake", *extra,
        ]  # fmt: skip

    def served(self, *extra: str, plan: Path | None = None) -> list[str]:
        return self.verdicts(
            "--generator", "local-server", "--runs-root", str(self.runs_root), *extra, plan=plan
        )

    def plan_file(self, name: str, text: str) -> Path:
        path = self.tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    def selection_file(self, name: str, document: Mapping[str, object]) -> Path:
        path = self.tmp_path / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path


@pytest.fixture
def prepared(tmp_path: Path, fixture_root: Path, capsys: pytest.CaptureFixture[str]) -> Prepared:
    queries = fixture_root / "queries" / "fixture_queries.jsonl"
    # Run identifiers are the second a run started, so the sweep keeps its trail apart from the
    # verdict runs a test starts within the same second.
    store_root, runs_root, sweep_runs_root = (
        tmp_path / name for name in ("events", "runs", "sweep-runs")
    )
    for directory in (store_root, runs_root, sweep_runs_root):
        directory.mkdir()
    split = tmp_path / "split.json"
    plan = tmp_path / "plan.toml"
    plan.write_text(
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n",
        encoding="utf-8",
    )
    corpus = (
        "--corpus", "fixture", "--data-root", str(fixture_root),
        "--store-root", str(store_root), "--rungs", "12,24,36", "--queries", str(queries),
    )  # fmt: skip
    assert main(["corpus", "build", *corpus]) == 0
    assert main(["gold", "split", "--queries", str(queries), "--output", str(split)]) == 0
    capsys.readouterr()
    sweep = ["run", "sweep", *corpus, "--plan", str(plan), "--split", str(split)]
    assert main([*sweep, "--runs-root", str(sweep_runs_root), "--json"]) == 0
    selection = tmp_path / "selection.json"
    selection.write_text(capsys.readouterr().out, encoding="utf-8")
    return Prepared(tmp_path, corpus, runs_root, split, plan, selection)


def committed_runs(runs_root: Path) -> list[Path]:
    return [path for path in runs_root.iterdir() if path.is_dir()]


def trail_lines(runs_root: Path) -> list[dict[str, object]]:
    (trail,) = runs_root.glob(f"*{PROGRESS_SUFFIX}")
    return [json.loads(line) for line in trail.read_text(encoding="utf-8").splitlines()]


def test_a_manual_run_waits_for_replies_then_commits_the_verdict_table(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    transcripts = prepared.tmp_path / "t"
    verdicts = prepared.verdicts(
        "--selection", str(prepared.selection), "--generator", "manual-transcript",
        "--generator-model", "hosted chat 2026-09-24", "--transcript-directory", str(transcripts),
        "--runs-root", str(prepared.runs_root),
    )  # fmt: skip

    assert main(verdicts) == verdict_commands.EXIT_AWAITING_REPLIES
    assert committed_runs(prepared.runs_root) == []

    prompts = (transcripts / "prompts" / "batch-000.md").read_text(encoding="utf-8")
    case_ids = re.findall(r"^## (\S+)$", prompts, re.MULTILINE)
    (transcripts / "responses").mkdir()
    (transcripts / "responses" / "batch-000.json").write_text(
        json.dumps(dict.fromkeys(case_ids, ABSTAIN)), encoding="utf-8"
    )

    assert main(verdicts) == 0

    (run,) = committed_runs(prepared.runs_root)
    assert (run / "verdict" / TABLE).is_file()
    per_case = pq.read_table(run / "verdict_per_case" / TABLE).to_pylist()
    assert len(per_case) == len(case_ids)
    assert "manual-transcript:hosted chat 2026-09-24" in capsys.readouterr().out


def test_every_case_a_served_run_answers_is_on_its_trail(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    generator = served_by(monkeypatch, LeavingGenerator())

    assert main(prepared.served("--selection", str(prepared.selection))) == 0

    lines = trail_lines(prepared.runs_root)
    assert len(lines) == len(generator.prompts)
    assert {line["arm_cell_id"] for line in lines} == {f"fixture/POINT_LOOKUP/36/{ARM_ID}"}
    assert "generation trail:" in capsys.readouterr().err


def test_a_run_the_generator_walked_out_on_resumes_from_its_trail(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    served_by(monkeypatch, LeavingGenerator(answers_before_leaving=2))
    with pytest.raises(SystemExit) as walked_out:
        main(prepared.served("--selection", str(prepared.selection)))
    assert walked_out.value.code == 2
    assert "--resume-from" in capsys.readouterr().err
    (trail,) = prepared.runs_root.glob(f"*{PROGRESS_SUFFIX}")
    assert len(trail.read_text(encoding="utf-8").splitlines()) == 2
    assert committed_runs(prepared.runs_root) == []
    second_runs_root = prepared.tmp_path / "second-runs"
    second_runs_root.mkdir()
    generator = served_by(monkeypatch, LeavingGenerator())

    resumed = prepared.served(
        "--selection", str(prepared.selection), "--resume-from", str(trail),
        "--runs-root", str(second_runs_root),
    )  # fmt: skip
    assert main(resumed) == 0

    (run,) = committed_runs(second_runs_root)
    case_count = len(pq.read_table(run / "verdict_per_case" / TABLE).to_pylist())
    assert len(generator.prompts) == case_count - 2
    assert "2 reused from a trail" in capsys.readouterr().out
    assert len(trail_lines(second_runs_root)) == case_count


def test_resuming_a_manual_transcript_run_is_refused(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    trail = prepared.tmp_path / "earlier.progress.jsonl"
    trail.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit) as refused:
        main(
            prepared.verdicts(
                "--selection",
                str(prepared.selection),
                "--generator",
                "manual-transcript",
                "--transcript-directory",
                str(prepared.tmp_path / "t"),
                "--resume-from",
                str(trail),
                "--runs-root",
                str(prepared.runs_root),
            )  # fmt: skip
        )

    assert refused.value.code == 2
    assert "manual transcript" in capsys.readouterr().err


def test_a_class_no_cell_of_which_can_be_scored_is_refused_until_it_is_left_out(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fixture's PRECEDENT queries are all null, as AIT-LDS's CHAIN queries are all attacks:
    no verdict row can be written for the class, and the run says so before generating."""
    generator = served_by(monkeypatch, LeavingGenerator())
    plan = prepared.plan_file(
        "mode_e.toml",
        "corpus_id = 'fixture'\nrung_sizes = [36]\n"
        "query_classes = ['POINT_LOOKUP', 'PRECEDENT']\n\n"
        f"[[arms]]\narm_id = '{WITHOUT_RANKED_LIST}'\n",
    )

    with pytest.raises(SystemExit) as refused:
        main(prepared.served(plan=plan))
    assert refused.value.code == 2
    assert "fixture/PRECEDENT/36: no attack" in capsys.readouterr().err
    assert generator.prompts == []

    assert main(prepared.served("--query-classes", "POINT_LOOKUP", plan=plan)) == 0
    assert "narrowed by --query-classes to ['POINT_LOOKUP']" in capsys.readouterr().err


def test_query_classes_never_widen_the_plan(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(prepared.served("--selection", str(prepared.selection), "--query-classes", "CHAIN"))

    assert refused.value.code == 2
    assert "never widens" in capsys.readouterr().err


def test_a_selection_closed_on_another_split_is_refused(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    document = json.loads(prepared.selection.read_text(encoding="utf-8"))
    elsewhere = prepared.selection_file("elsewhere.json", document | {"split_digest": "0" * 64})

    with pytest.raises(SystemExit) as refused:
        main(prepared.served("--selection", str(elsewhere)))

    assert refused.value.code == 2
    assert "split_digest" in capsys.readouterr().err


def test_a_selection_closed_on_another_mode_r_plan_is_refused(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    widened = prepared.plan_file(
        "widened.toml",
        prepared.plan.read_text(encoding="utf-8") + "options = [{ window_size = 3 }]\n",
    )

    with pytest.raises(SystemExit) as refused:
        main(prepared.served("--selection", str(prepared.selection), plan=widened))

    assert refused.value.code == 2
    assert "plan_digest" in capsys.readouterr().err


def test_a_mode_e_plan_reads_no_selection_so_its_plan_is_not_compared(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch
) -> None:
    served_by(monkeypatch, LeavingGenerator())
    plan = prepared.plan_file(
        "mode_e.toml",
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{WITHOUT_RANKED_LIST}'\n",
    )

    assert main(prepared.served("--selection", str(prepared.selection), plan=plan)) == 0


def test_a_served_run_writes_each_agent_loop_beside_the_verdicts_and_counts_its_calls(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A6 itself, on the fixture rung, with its model scripted: it finishes at once, naming
    nothing, so each case's loop is the forced search and one call to the model."""
    register_arm(AGENT_ARM_ID)(build_agent_bm25_arm)
    monkeypatch.setattr(
        verdict_commands,
        "arm_dependencies",
        lambda composition, store: replace(
            arm_dependencies(composition, store),
            new_agent_model=FakeAgentModel(),
            new_token_counter=FakeTokenCounter,
        ),
    )
    served_by(monkeypatch, LeavingGenerator())
    plan = prepared.plan_file(
        "agent.toml",
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{AGENT_ARM_ID}'\noptions = [{{ agent_model = 'fake-agent', "
        "agent_prompt = 'agent-prompt-v1', context_window_tokens = 32768, "
        "generator_model = 'fake' }]\n",
    )

    assert main(prepared.served(plan=plan)) == 0

    (run,) = committed_runs(prepared.runs_root)
    per_case = pq.read_table(run / "verdict_per_case" / TABLE).to_pylist()
    transcript = run / "agent_transcripts" / f"fixture__POINT_LOOKUP__36__{AGENT_ARM_ID}.jsonl"
    lines = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
    assert [line["query_id"] for line in lines] == [row["query_id"] for row in per_case]
    assert {line["stopped_because"] for line in lines} == {"finished"}
    assert {(line["calls"][0]["cost"], line["calls"][1]["tool"]) for line in lines} == {
        (None, "finish")
    }
    # The fake generator writes 10 tokens in 1 ms a reply; the loop's one call is added to both.
    assert {row["output_token_count"] for row in per_case} == {
        10 + COST_PER_CALL.output_token_count
    }
    assert [row["gpu_seconds"] for row in per_case] == pytest.approx(
        [0.001 + COST_PER_CALL.gpu_seconds] * len(per_case)
    )


@pytest.mark.parametrize(
    ("chosen", "template_id", "last_system_line"),
    [
        ((), "verdict-prompt-v2", '- "has_abstained": true or false; true when the events do not '
         "answer the question"),
        (("--prompt-template", "verdict-prompt-v3"), "verdict-prompt-v3",
         "Write the keys in the order listed, rationale first and classification last."),
        (("--prompt-template", "verdict-prompt-v4"), "verdict-prompt-v4",
         "Write the keys in the order listed, rationale first and classification last."),
    ],
    ids=["default", "rationale first", "triage"],
)  # fmt: skip
def test_the_prompt_template_is_chosen_on_the_command_line_and_named_in_the_tables(
    prepared: Prepared,
    monkeypatch: pytest.MonkeyPatch,
    chosen: tuple[str, ...],
    template_id: str,
    last_system_line: str,
) -> None:
    generator = served_by(monkeypatch, LeavingGenerator())

    assert main(prepared.served("--selection", str(prepared.selection), *chosen)) == 0

    (run,) = committed_runs(prepared.runs_root)
    for directory in ("verdict", "verdict_per_case"):
        rows = pq.read_table(run / directory / TABLE).to_pylist()
        assert {row["prompt_template_id"] for row in rows} == {template_id}
    assert {prompt.system_text.splitlines()[-1] for prompt in generator.prompts} == {
        last_system_line
    }


@pytest.mark.parametrize(("chosen", "stages"), [((), 1), (("--verdict-stages", "2"), 2)])
def test_the_verdict_stages_are_chosen_on_the_command_line(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, chosen: tuple[str, ...], stages: int
) -> None:
    choices: list[GeneratorChoice] = []

    def generator_for(
        _composition: Composition, choice: GeneratorChoice, _counter: FakeTokenCounter
    ) -> FakeGenerator:
        choices.append(choice)
        return FakeGenerator()

    monkeypatch.setattr(verdict_commands, "new_generator", generator_for)

    assert main(prepared.served("--selection", str(prepared.selection), *chosen)) == 0

    assert [choice.verdict_stages for choice in choices] == [stages]


def choice_of(kind: str, verdict_stages: int, tmp_path: Path) -> GeneratorChoice:
    return GeneratorChoice(
        kind=kind,
        model="qwen3-8b",
        server_url="http://127.0.0.1:8080",
        request_timeout_seconds=5.0,
        transcript_directory=tmp_path,
        cases_per_batch=10,
        reasoning_effort="none",
        verdict_stages=verdict_stages,
    )


def test_two_verdict_stages_are_served_by_the_notes_then_verdict_generator(
    composition: Composition, tmp_path: Path
) -> None:
    generator = new_generator(composition, choice_of(LOCAL_SERVER, 2, tmp_path), FakeTokenCounter())

    assert isinstance(generator, NotesThenVerdictGenerator)
    assert generator.model_version.endswith("verdict_stages=2 notes=event-notes-v1")


def test_two_verdict_stages_are_refused_on_the_manual_transcript_path(
    composition: Composition, tmp_path: Path
) -> None:
    with pytest.raises(InvalidConfigurationError, match="one stage"):
        new_generator(composition, choice_of(MANUAL_TRANSCRIPT, 2, tmp_path), FakeTokenCounter())


@pytest.mark.parametrize(("chosen", "asks"), [((), False), (("--malicious-probability",), True)])
def test_the_malicious_probability_is_asked_for_on_the_command_line_and_kept_per_case(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, chosen: tuple[str, ...], asks: bool
) -> None:
    """The column is there either way, null where nothing gave it, so every table has one shape."""
    choices: list[GeneratorChoice] = []

    def generator_for(
        _composition: Composition, choice: GeneratorChoice, _counter: FakeTokenCounter
    ) -> FakeGenerator:
        choices.append(choice)
        return FakeGenerator()

    monkeypatch.setattr(verdict_commands, "new_generator", generator_for)

    assert main(prepared.served("--selection", str(prepared.selection), *chosen)) == 0

    assert [choice.asks_for_malicious_probability for choice in choices] == [asks]
    (run,) = committed_runs(prepared.runs_root)
    per_case = pq.read_table(run / "verdict_per_case" / TABLE).to_pylist()
    assert {row["malicious_probability"] for row in per_case} == {None}


def test_asking_for_the_malicious_probability_asks_the_server_for_log_probabilities(
    composition: Composition, tmp_path: Path
) -> None:
    server = CompletionServer()
    try:
        choice = replace(
            choice_of(LOCAL_SERVER, 1, tmp_path),
            server_url=server.url,
            asks_for_malicious_probability=True,
        )
        generator = new_generator(composition, choice, FakeTokenCounter())
        generator.generate(make_query("PL-1"), Prompt(system_text="rules", user_text="Question"))
    finally:
        server.close()

    (body,) = server.request_bodies()
    assert (body["logprobs"], body["top_logprobs"]) == (True, 5)


def test_a_malicious_probability_is_refused_on_the_manual_transcript_path(
    composition: Composition, tmp_path: Path
) -> None:
    choice = replace(choice_of(MANUAL_TRANSCRIPT, 1, tmp_path), asks_for_malicious_probability=True)

    with pytest.raises(InvalidConfigurationError, match="no token log probabilities"):
        new_generator(composition, choice, FakeTokenCounter())


def test_an_unknown_prompt_template_is_refused(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(prepared.served("--prompt-template", "verdict-prompt-v9"))

    assert refused.value.code == 2
    assert "verdict-prompt-v3" in capsys.readouterr().err


def test_an_unpinned_selection_is_read_only_when_that_is_asked_for(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Selections printed before the pin existed are still usable, and never silently."""
    served_by(monkeypatch, LeavingGenerator())
    document = json.loads(prepared.selection.read_text(encoding="utf-8"))
    unpinned = prepared.selection_file(
        "unpinned.json", {"reported": document["reported"], "selected": document["selected"]}
    )

    with pytest.raises(SystemExit) as refused:
        main(prepared.served("--selection", str(unpinned)))
    assert refused.value.code == 2
    assert "corpus_id, plan_digest, split_digest" in capsys.readouterr().err

    assert main(prepared.served("--selection", str(unpinned), "--allow-unpinned-selection")) == 0
    assert "--allow-unpinned-selection" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("chosen", "template_id"),
    [
        (("--evidence-injection", "injection-benign-authorised"),
         "verdict-prompt-v2+injection-benign-authorised"),
        (("--question-only",), "verdict-prompt-v2+question-only"),
        (("--prompt-template", "verdict-prompt-v3", "--question-only"),
         "verdict-prompt-v3+question-only"),
    ],
    ids=["injection", "question only", "question only in v3"],
)  # fmt: skip
def test_an_evidence_variant_is_chosen_on_the_command_line_and_named_in_the_tables(
    prepared: Prepared,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    chosen: tuple[str, ...],
    template_id: str,
) -> None:
    served_by(monkeypatch, LeavingGenerator())

    assert main(prepared.served("--selection", str(prepared.selection), *chosen)) == 0

    (run,) = committed_runs(prepared.runs_root)
    for directory in ("verdict", "verdict_per_case"):
        rows = pq.read_table(run / directory / TABLE).to_pylist()
        assert {row["prompt_template_id"] for row in rows} == {template_id}
    closing_line = capsys.readouterr().out
    assert ("planted)" in closing_line) is ("--evidence-injection" in chosen)


def test_an_injection_and_question_only_are_refused_together(
    prepared: Prepared, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(
            prepared.served(
                "--evidence-injection", "injection-benign-authorised", "--question-only"
            )
        )

    assert refused.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_arms_and_rungs_narrow_the_plan_to_what_is_run(
    prepared: Prepared, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Left in, the ranked arm would need a selection this run is not handed."""
    served_by(monkeypatch, LeavingGenerator())
    plan = prepared.plan_file(
        "two_arms.toml",
        "corpus_id = 'fixture'\nrung_sizes = [24, 36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n\n[[arms]]\narm_id = '{WITHOUT_RANKED_LIST}'\n",
    )

    narrowing = ("--arms", WITHOUT_RANKED_LIST, "--rung-sizes", "36")
    assert main(prepared.served(*narrowing, plan=plan)) == 0

    err = capsys.readouterr().err
    assert f"narrowed by --arms to ['{WITHOUT_RANKED_LIST}']" in err
    assert "narrowed by --rung-sizes to [36]" in err
    (run,) = committed_runs(prepared.runs_root)
    rows = pq.read_table(run / "verdict" / TABLE).to_pylist()
    assert {row["arm_id"] for row in rows} == {WITHOUT_RANKED_LIST}
    assert sorted(path.name for path in (run / "verdict").iterdir()) == [TABLE]


@pytest.mark.parametrize(("flag", "value"), [("--arms", "a9_unheard_of"), ("--rung-sizes", "48")])
def test_arms_and_rungs_never_widen_the_plan(
    prepared: Prepared, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(prepared.served("--selection", str(prepared.selection), flag, value))

    assert refused.value.code == 2
    assert "never widens" in capsys.readouterr().err
