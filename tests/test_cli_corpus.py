"""The corpus commands refuse to guess where data lives, and run end to end on the fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ait_lds_builders import write_testbed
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
                "cam_lds",
                "--data-root",
                str(fixture_root),
                "--store-root",
                str(store_root),
            ]
        )

    assert refused.value.code == 2
    assert "cam_lds" in capsys.readouterr().err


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


def test_ait_lds_builds_and_verifies_from_its_archives_under_the_data_root(
    tmp_path: Path, store_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    benign = [
        f"Jan 22 {hour:02d}:00:00 vpn su[1]: Successful su for user{hour} by root"
        for hour in range(20)
    ]
    attack = [
        f"Jan 22 21:00:0{second} vpn su[2]: Successful su for jhall by www-data"
        for second in range(2)
    ]
    write_testbed(
        tmp_path / "ait_lds",
        "russellmitchell",
        {"vpn/logs/auth.log": benign + attack},
        labels={
            "vpn/logs/auth.log": [
                (21, ["foothold", "attacker_vpn"]),
                (22, ["foothold", "attacker_vpn"]),
            ]
        },
    )
    common = ["--corpus", "ait_lds", "--data-root", str(tmp_path), "--store-root", str(store_root)]

    assert main(["corpus", "build", *common, "--rungs", "11,22"]) == 0
    assert main(["corpus", "verify", *common, "--rungs", "11,22"]) == 0
    assert "rung 22: 22 events" in capsys.readouterr().out


SET_DIGEST = "d8da179e172901a93f347bd2d2a99eb971aaaa4b6a011f1bf1519c0be39a5174"
"""`shasum -a 256 *_no-pcaps.zip | shasum -a 256` over the two archives below, worked out with
the standard tool so the digest can be checked by hand on any machine (`sha256sum` on Linux)."""


def place_two_archives(data_root: Path) -> None:
    corpus = data_root / "ait_lds"
    corpus.mkdir(parents=True)
    (corpus / "fox_no-pcaps.zip").write_bytes(b"alpha")
    (corpus / "wilson_no-pcaps.zip").write_bytes(b"beta")
    (corpus / "notes.txt").write_bytes(b"not an archive of the corpus")


def config_with_ait_lds_digest(config_directory: Path, tmp_path: Path, digest: str) -> Path:
    copied = tmp_path / "config"
    shutil.copytree(config_directory, copied)
    manifest = copied / "corpora.toml"
    text = manifest.read_text()
    block_start = text.index("[corpora.ait_lds]")
    line_start = text.index("sha256 = ", block_start)
    line_end = text.index("\n", line_start)
    manifest.write_text(text[:line_start] + f'sha256 = "{digest}"' + text[line_end:])
    return copied


def test_fetch_prints_the_digest_of_the_placed_archives_for_pinning(
    config_directory: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    place_two_archives(tmp_path / "data")
    config = config_with_ait_lds_digest(config_directory, tmp_path, "pending")

    arguments = ["--config-dir", str(config), "corpus", "fetch", "--corpus", "ait_lds"]
    assert main([*arguments, "--data-root", str(tmp_path / "data")]) == 0

    printed = capsys.readouterr().out
    assert SET_DIGEST in printed
    assert "config/corpora.toml" in printed


def test_fetch_confirms_archives_that_match_the_pinned_digest(
    config_directory: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    place_two_archives(tmp_path / "data")
    config = config_with_ait_lds_digest(config_directory, tmp_path, SET_DIGEST)

    arguments = ["--config-dir", str(config), "corpus", "fetch", "--corpus", "ait_lds"]
    assert main([*arguments, "--data-root", str(tmp_path / "data")]) == 0

    assert "archives match the pinned digest" in capsys.readouterr().out


def test_fetch_refuses_archives_that_differ_from_the_pinned_digest(
    config_directory: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    place_two_archives(tmp_path / "data")
    config = config_with_ait_lds_digest(config_directory, tmp_path, "0" * 64)

    arguments = ["--config-dir", str(config), "corpus", "fetch", "--corpus", "ait_lds"]
    with pytest.raises(SystemExit) as refused:
        main([*arguments, "--data-root", str(tmp_path / "data")])

    assert refused.value.code == 2
    assert SET_DIGEST in capsys.readouterr().err
