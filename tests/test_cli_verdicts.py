"""`bakeoff run verdicts` end to end on the fixture corpus, through the manual transcript path.

The first run writes every prompt and exits 3 with nothing committed; replies are pasted; the
second run reads them and commits the verdict table. The tokeniser is the word-counting fake,
because the real one is a model download the suite never makes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.entrypoints import verdict_commands
from bakeoff.entrypoints.cli import main
from fake_token_counter import FakeTokenCounter

ARM_ID = "a1_everything"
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


class EverythingArm:
    """Hands over the rung in time order, cut at depth."""

    def __init__(
        self, dependencies: ArmDependencies, _options: Mapping[str, ProtocolValue]
    ) -> None:
        self._store = dependencies.event_store
        self._events: tuple[NormalizedEvent, ...] = ()

    @property
    def arm_id(self) -> str:
        return ARM_ID

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        self._events = tuple(self._store.read(corpus_slice))
        return IndexStatistics(document_count=len(self._events), build_seconds=0.0, size_bytes=1)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=ARM_ID,
            evidence=tuple(
                RetrievedEvidence(event.event_id, event.message, 1.0, rank)
                for rank, event in enumerate(self._events[:depth], start=1)
            ),
            retrieval_latency_ms=1.0,
            config_hash="test",
        )


@pytest.fixture(autouse=True)
def isolated(empty_arm_registry: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ARG001
    monkeypatch.delenv("BAKEOFF_DATA_ROOT", raising=False)
    monkeypatch.setattr(verdict_commands, "new_token_counter", lambda _model_id: FakeTokenCounter())
    register_arm(ARM_ID)(EverythingArm)


def test_a_manual_run_waits_for_replies_then_commits_the_verdict_table(
    tmp_path: Path, fixture_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    queries = fixture_root / "queries" / "fixture_queries.jsonl"
    store_root, runs_root, transcripts = (tmp_path / name for name in ("events", "runs", "t"))
    store_root.mkdir()
    runs_root.mkdir()
    split = tmp_path / "split.json"
    plan = tmp_path / "plan.toml"
    plan.write_text(
        "corpus_id = 'fixture'\nrung_sizes = [36]\nquery_classes = ['POINT_LOOKUP']\n\n"
        f"[[arms]]\narm_id = '{ARM_ID}'\n",
        encoding="utf-8",
    )
    corpus = [
        "--corpus", "fixture", "--data-root", str(fixture_root),
        "--store-root", str(store_root), "--rungs", "12,24,36", "--queries", str(queries),
    ]  # fmt: skip
    assert main(["corpus", "build", *corpus]) == 0
    assert main(["gold", "split", "--queries", str(queries), "--output", str(split)]) == 0
    capsys.readouterr()
    sweep = ["run", "sweep", *corpus, "--plan", str(plan), "--split", str(split)]
    assert main([*sweep, "--runs-root", str(runs_root), "--json"]) == 0
    selection = tmp_path / "selection.json"
    selection.write_text(capsys.readouterr().out, encoding="utf-8")
    verdicts = [
        "run", "verdicts", *corpus, "--plan", str(plan), "--split", str(split),
        "--selection", str(selection), "--generator", "manual-transcript",
        "--generator-model", "hosted chat 2026-09-24", "--tokenizer-model", "fake",
        "--transcript-directory", str(transcripts), "--runs-root", str(runs_root),
    ]  # fmt: skip

    assert main(verdicts) == verdict_commands.EXIT_AWAITING_REPLIES
    assert [path for path in runs_root.iterdir() if path.is_dir()] == []

    prompts = (transcripts / "prompts" / "batch-000.md").read_text(encoding="utf-8")
    case_ids = re.findall(r"^## (\S+)$", prompts, re.MULTILINE)
    (transcripts / "responses").mkdir()
    (transcripts / "responses" / "batch-000.json").write_text(
        json.dumps(dict.fromkeys(case_ids, ABSTAIN)), encoding="utf-8"
    )

    assert main(verdicts) == 0

    (run,) = (path for path in runs_root.iterdir() if path.is_dir())
    assert (run / "verdict" / "fixture__POINT_LOOKUP__36.parquet").is_file()
    assert "manual-transcript:hosted chat 2026-09-24" in capsys.readouterr().out
