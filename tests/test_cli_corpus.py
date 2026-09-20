"""The corpus commands refuse to guess where data lives, and run end to end on the fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from bakeoff.entrypoints.cli import main

RUNGS = "12,24,36"


@pytest.fixture(autouse=True)
def no_ambient_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAKEOFF_DATA_ROOT", raising=False)


@pytest.fixture
def store_root(tmp_path: Path) -> Path:
    directory = tmp_path / "events"
    directory.mkdir()
    return directory


def build_arguments(fixture_root: Path, store_root: Path, *extra: str) -> list[str]:
    return [
        "corpus",
        "build",
        "--corpus",
        "fixture",
        "--data-root",
        str(fixture_root),
        "--store-root",
        str(store_root),
        "--rungs",
        RUNGS,
        *extra,
    ]


@pytest.mark.parametrize("command", ["build", "verify", "fetch"])
def test_every_corpus_command_refuses_to_run_without_a_data_root(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(["corpus", command, "--corpus", "fixture"])

    assert refused.value.code == 2
    assert "CorpusNotAvailableError" in capsys.readouterr().err


def test_a_data_root_that_does_not_exist_is_refused(
    tmp_path: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(build_arguments(tmp_path / "absent", store_root))

    assert refused.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_the_data_root_can_come_from_the_environment(
    fixture_root: Path,
    store_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("BAKEOFF_DATA_ROOT", str(fixture_root))
    arguments = ["corpus", "build", "--corpus", "fixture", "--store-root", str(store_root)]

    assert main([*arguments, "--rungs", RUNGS]) == 0
    assert "36" in capsys.readouterr().out


def test_a_corpus_with_no_loader_yet_is_refused_by_name(
    fixture_root: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        main(
            [
                "corpus",
                "build",
                "--corpus",
                "ait_lds",
                "--data-root",
                str(fixture_root),
                "--store-root",
                str(store_root),
            ]
        )

    assert refused.value.code == 2
    assert "ait_lds" in capsys.readouterr().err


def test_build_writes_one_parquet_file_per_rung(
    fixture_root: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(build_arguments(fixture_root, store_root)) == 0

    assert len(list(store_root.glob("*.parquet"))) == 3
    printed = capsys.readouterr().out
    for rung in RUNGS.split(","):
        assert f"rung {rung}" in printed


def test_verify_passes_on_what_build_wrote(
    fixture_root: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(build_arguments(fixture_root, store_root)) == 0
    capsys.readouterr()

    verify_arguments = build_arguments(fixture_root, store_root)
    verify_arguments[1] = "verify"

    assert main(verify_arguments) == 0
    assert "passed" in capsys.readouterr().out


def test_verify_fails_loudly_when_a_rung_is_missing(
    fixture_root: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(build_arguments(fixture_root, store_root)) == 0
    next(store_root.glob("*.r24.*.parquet")).unlink()
    capsys.readouterr()
    verify_arguments = build_arguments(fixture_root, store_root)
    verify_arguments[1] = "verify"

    with pytest.raises(SystemExit) as refused:
        main(verify_arguments)

    assert refused.value.code == 2
    assert "CorpusNotAvailableError" in capsys.readouterr().err


def test_building_the_same_rungs_twice_is_refused_rather_than_overwritten(
    fixture_root: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(build_arguments(fixture_root, store_root)) == 0

    with pytest.raises(SystemExit) as refused:
        main(build_arguments(fixture_root, store_root))

    assert refused.value.code == 2
    assert "SliceAlreadyWrittenError" in capsys.readouterr().err


def test_the_with_and_without_drain_builds_coexist_in_one_store(
    fixture_root: Path, store_root: Path
) -> None:
    assert main(build_arguments(fixture_root, store_root, "--template-mining", "drain3")) == 0
    assert main(build_arguments(fixture_root, store_root, "--template-mining", "none")) == 0

    assert len(list(store_root.glob("*.parquet"))) == 6


def test_fetch_states_what_to_download_and_never_downloads(
    fixture_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(["corpus", "fetch", "--corpus", "lanl_cyber1", "--data-root", str(fixture_root)]) == 0
    )

    printed = capsys.readouterr().out
    assert "https://csr.lanl.gov/data/cyber1/" in printed
    assert "registration" in printed.lower()
