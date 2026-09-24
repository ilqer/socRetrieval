from __future__ import annotations

import json
from pathlib import Path

import pytest

from bakeoff.entrypoints.cli import main


def test_config_show_prints_a_config_hash(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "show"]) == 0
    assert "config hash" in capsys.readouterr().out


def test_the_config_hash_is_the_same_twice_running(capsys: pytest.CaptureFixture[str]) -> None:
    """The Phase 0 gate: an unstable hash means runs could never be compared."""
    hashes = []
    for _ in range(2):
        assert main(["config", "show", "--json"]) == 0
        hashes.append(json.loads(capsys.readouterr().out)["config_hash"])
    assert hashes[0] == hashes[1]


def test_the_summary_counts_what_the_protocol_holds(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "show", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["entry_count"] == sum(summary["entries_by_status"].values())
    assert summary["template_mask_count"] > 0
    assert summary["corpus_count"] > 0


def test_only_the_fetched_corpus_has_its_digest_pinned(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AIT-LDS is the one corpus fetched so far; every other digest is still pending."""
    assert main(["config", "show", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["corpora_with_pinned_digest"] == 1


def test_the_arm_listing_names_what_is_actually_registered(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["arms", "list", "--json"]) == 0

    assert "a1_bm25" in json.loads(capsys.readouterr().out)["registered_arms"]


@pytest.mark.usefixtures("empty_arm_registry")
def test_the_arm_listing_is_honest_when_nothing_is_registered(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["arms", "list"]) == 0
    assert "no arms registered yet" in capsys.readouterr().out


def test_a_missing_config_directory_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_status:
        main(["--config-dir", str(tmp_path), "config", "show"])
    assert exit_status.value.code == 2
