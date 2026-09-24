"""`bakeoff gold validate | split | shortcuts` end to end on the fixture, and one deliberately
broken query set per outcome. Exit 0 is a pass, 1 is a named rule violation, 2 is a refusal to run
at all."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bakeoff.adapters.shortcut_check_file import read_shortcut_check
from bakeoff.entrypoints.cli import main

RUNGS = "12,24,36"
FIXTURE_SCALE = [
    "--minimum-cases-per-class",
    "1",
    "--minimum-null-cases-per-class",
    "1",
    "--minimum-answerable-malicious-cases-per-class",
    "0",
]


@pytest.fixture(autouse=True)
def no_ambient_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAKEOFF_DATA_ROOT", raising=False)


@pytest.fixture
def store_root(tmp_path: Path) -> Path:
    directory = tmp_path / "events"
    directory.mkdir()
    return directory


@pytest.fixture
def queries_path(fixture_root: Path) -> Path:
    return fixture_root / "queries" / "fixture_queries.jsonl"


def shared(fixture_root: Path, store_root: Path, queries: Path) -> list[str]:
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


def build(fixture_root: Path, store_root: Path, queries: Path) -> int:
    return main(["corpus", "build", *shared(fixture_root, store_root, queries)])


def validate(fixture_root: Path, store_root: Path, queries: Path, *extra: str) -> int:
    return main(["gold", "validate", *shared(fixture_root, store_root, queries), *extra])


def rewrite_query(source: Path, target: Path, query_id: str, **changes: object) -> Path:
    lines = []
    for line in source.read_text().splitlines():
        record = json.loads(line)
        if record["query_id"] == query_id:
            record.update(changes)
        lines.append(json.dumps(record))
    target.write_text("\n".join(lines) + "\n")
    return target


# ---- the gate -----------------------------------------------------------------------------------


def test_validation_passes_on_the_fixture_corpus_with_its_authored_queries(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()

    assert validate(fixture_root, store_root, queries_path, *FIXTURE_SCALE) == 0

    assert "passed" in capsys.readouterr().out


def test_validation_fails_the_protocol_counts_a_fixture_cannot_meet(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ten queries are far short of 150 per class; that shortfall is what the gate is for."""
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()

    assert validate(fixture_root, store_root, queries_path) == 1

    printed = capsys.readouterr().out
    assert "ClassMeetsMinimumCaseCount: POINT_LOOKUP" in printed
    assert "ClassMeetsMinimumCaseCount: CHAIN" in printed
    assert "validation failed" in printed


def test_one_class_may_be_held_to_its_own_floor(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The fixture's PRECEDENT has one seed. Two per class fails it; PRECEDENT=1 spares it, and the
    other classes stay held to two."""
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()
    shared_floor = [
        "--minimum-cases-per-class",
        "2",
        "--minimum-null-cases-per-class",
        "1",
        "--minimum-answerable-malicious-cases-per-class",
        "0",
    ]

    assert validate(fixture_root, store_root, queries_path, *shared_floor) == 1
    printed = capsys.readouterr().out
    assert "ClassMeetsMinimumCaseCount: PRECEDENT holds 1" in printed
    assert "ClassMeetsMinimumCaseCount: CHAIN" not in printed

    assert (
        validate(
            fixture_root,
            store_root,
            queries_path,
            *shared_floor,
            "--minimum-cases-per-class",
            "PRECEDENT=1",
            "--null-case-share-target",
            "CHAIN=0",
        )
        == 0
    )


def test_a_floor_for_an_unknown_class_or_a_malformed_value_is_refused(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as refused:
        validate(fixture_root, store_root, queries_path, "--minimum-cases-per-class", "TRIAGE=1")
    assert refused.value.code == 2
    assert "names no query class" in capsys.readouterr().err

    with pytest.raises(SystemExit) as refused:
        validate(fixture_root, store_root, queries_path, "--minimum-cases-per-class", "many")
    assert refused.value.code == 2
    assert "takes N or CLASS=N" in capsys.readouterr().err


def test_a_query_that_expects_an_answer_but_finds_none_is_rejected_by_name(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = rewrite_query(
        queries_path,
        tmp_path / "broken.jsonl",
        "PL-0002",
        expected={"classification": "benign", "answer_set": ["svc_backup"], "abstain": False},
    )
    assert build(fixture_root, store_root, broken) == 0
    capsys.readouterr()

    assert validate(fixture_root, store_root, broken, *FIXTURE_SCALE) == 1

    printed = capsys.readouterr().out
    assert "NullQueryRequiresAbstention: PL-0002" in printed
    assert "empty by accident" in printed


def test_a_query_that_abstains_yet_has_an_answer_is_rejected_by_name(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = rewrite_query(
        queries_path,
        tmp_path / "broken.jsonl",
        "PL-0001",
        expected={"classification": "benign", "answer_set": [], "abstain": True},
    )
    assert build(fixture_root, store_root, broken) == 0
    capsys.readouterr()

    assert validate(fixture_root, store_root, broken, *FIXTURE_SCALE) == 1

    assert "AbstentionRequiresNullQuery: PL-0001" in capsys.readouterr().out


def test_building_with_bedrock_the_corpus_does_not_hold_is_refused(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = rewrite_query(
        queries_path, tmp_path / "broken.jsonl", "PL-0001", hard_negative_ids=["auth:1", "auth:99"]
    )

    with pytest.raises(SystemExit) as refused:
        build(fixture_root, store_root, broken)

    assert refused.value.code == 2
    refusal = capsys.readouterr().err
    assert "BedrockMissingAtMinimumRungError" in refusal
    assert "auth:99" in refusal


def test_rungs_built_from_other_queries_are_not_taken_for_these_ones(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The bedrock is part of a slice's identity: validating a query set against rungs pinned for
    another one is refused rather than judged against the wrong events."""
    assert build(fixture_root, store_root, queries_path) == 0
    other = rewrite_query(
        queries_path,
        tmp_path / "other.jsonl",
        "PL-0001",
        hard_negative_ids=["auth:1", "auth:3", "auth:5", "auth:16"],
    )

    with pytest.raises(SystemExit) as refused:
        validate(fixture_root, store_root, other, *FIXTURE_SCALE)

    assert refused.value.code == 2
    assert "CorpusNotAvailableError" in capsys.readouterr().err


def test_a_malformed_query_file_is_refused_with_its_line(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text(queries_path.read_text() + "{not json\n")

    with pytest.raises(SystemExit) as refused:
        build(fixture_root, store_root, malformed)

    assert refused.value.code == 2
    assert "MalformedQueryRecordError" in capsys.readouterr().err


def test_a_data_root_is_required(capsys: pytest.CaptureFixture[str], queries_path: Path) -> None:
    with pytest.raises(SystemExit) as refused:
        main(["gold", "validate", "--corpus", "fixture", "--queries", str(queries_path)])

    assert refused.value.code == 2
    assert "CorpusNotAvailableError" in capsys.readouterr().err


# ---- the split ----------------------------------------------------------------------------------


def test_the_split_is_drawn_once_and_matches_the_committed_regression_pin(
    queries_path: Path,
    fixture_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The pin is code-generated, not hand-derived: it guards against the draw changing silently
    (a different random algorithm, a changed seed) after results have been selected on it."""
    output = tmp_path / "split.json"

    assert main(["gold", "split", "--queries", str(queries_path), "--output", str(output)]) == 0

    assert output.read_bytes() == (fixture_root / "expected" / "fixture_split.json").read_bytes()
    assert "tuning" in capsys.readouterr().out


def test_the_split_keeps_the_hand_counted_number_of_clusters_on_each_side(
    queries_path: Path, tmp_path: Path
) -> None:
    """Seeds per class are 4, 1 and 2, so 30% rounded half up is 1, 0 and 1 tuning clusters."""
    output = tmp_path / "split.json"
    main(["gold", "split", "--queries", str(queries_path), "--output", str(output)])

    assignments = json.loads(output.read_text())["assignments"]

    tuning_clusters: dict[str, set[str]] = {}
    for entry in assignments:
        if entry["role"] == "tuning":
            tuning_clusters.setdefault(entry["class"], set()).add(entry["cluster_id"])
    assert {name: len(ids) for name, ids in tuning_clusters.items()} == {
        "POINT_LOOKUP": 1,
        "CHAIN": 1,
    }


def test_a_second_draw_over_an_existing_split_is_refused(
    queries_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "split.json"
    assert main(["gold", "split", "--queries", str(queries_path), "--output", str(output)]) == 0
    before = output.read_bytes()

    with pytest.raises(SystemExit) as refused:
        main(["gold", "split", "--queries", str(queries_path), "--output", str(output)])

    assert refused.value.code == 2
    assert "SplitAlreadyDrawnError" in capsys.readouterr().err
    assert output.read_bytes() == before


def test_validation_accepts_the_split_it_was_drawn_with(
    fixture_root: Path, store_root: Path, queries_path: Path, tmp_path: Path
) -> None:
    split = tmp_path / "split.json"
    main(["gold", "split", "--queries", str(queries_path), "--output", str(split)])
    assert build(fixture_root, store_root, queries_path) == 0

    assert (
        validate(fixture_root, store_root, queries_path, *FIXTURE_SCALE, "--split", str(split)) == 0
    )


def test_validation_rejects_a_split_where_a_paraphrase_straddles(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split = tmp_path / "split.json"
    main(["gold", "split", "--queries", str(queries_path), "--output", str(split)])
    document = json.loads(split.read_text())
    paraphrase = next(entry for entry in document["assignments"] if entry["query_id"] == "PL-0004")
    paraphrase["role"] = "reporting" if paraphrase["role"] == "tuning" else "tuning"
    split.write_text(json.dumps(document))
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()

    assert (
        validate(fixture_root, store_root, queries_path, *FIXTURE_SCALE, "--split", str(split)) == 1
    )

    assert "SeedClusterNeverStraddlesSplit" in capsys.readouterr().out


def test_the_same_split_comes_from_the_queries_in_any_order(
    queries_path: Path, tmp_path: Path
) -> None:
    reversed_file = tmp_path / "reversed.jsonl"
    reversed_file.write_text("\n".join(reversed(queries_path.read_text().splitlines())) + "\n")

    main(["gold", "split", "--queries", str(queries_path), "--output", str(tmp_path / "a.json")])
    main(["gold", "split", "--queries", str(reversed_file), "--output", str(tmp_path / "b.json")])

    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_corpus_verify_accepts_rungs_pinned_for_a_query_set(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Pinning bedrock must not break nesting, whole units or the native anomaly ratio."""
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()

    assert main(["corpus", "verify", *shared(fixture_root, store_root, queries_path)]) == 0

    assert "passed" in capsys.readouterr().out


# ---- the shortcut check -------------------------------------------------------------------------


def take_shortcut_check(fixture_root: Path, store_root: Path, queries: Path, output: Path) -> int:
    return main(
        ["gold", "shortcuts", *shared(fixture_root, store_root, queries), "--output", str(output)]
    )


def test_the_shortcut_check_is_taken_on_every_built_rung_and_written_for_the_report(
    fixture_root: Path,
    store_root: Path,
    queries_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert build(fixture_root, store_root, queries_path) == 0
    capsys.readouterr()
    output = tmp_path / "shortcut_check.json"

    assert take_shortcut_check(fixture_root, store_root, queries_path, output) == 0

    assert [rung.rung_size for rung in read_shortcut_check(output).rungs] == [12, 24, 36]
    printed = capsys.readouterr().out
    assert "rung 36: S3 contaminated: none" in printed
    assert "S4 POINT_LOOKUP: 3 of 5 queries hold an attack-only token" in printed


def test_the_attackers_address_leaks_from_a_lookup_that_names_it(
    fixture_root: Path, store_root: Path, queries_path: Path, tmp_path: Path
) -> None:
    """PL-0001 names 203.0.113.44 mid-sentence, and only the attack lines hold it. CH-0002 names it
    at the end of a sentence, where the tokeniser keeps the full stop, so BM25 would not match it
    there and neither does S4."""
    assert build(fixture_root, store_root, queries_path) == 0
    output = tmp_path / "shortcut_check.json"

    assert take_shortcut_check(fixture_root, store_root, queries_path, output) == 0

    at_largest_rung = read_shortcut_check(output).at_rung(36).leaked_terms_by_query_id
    assert "203.0.113.44" in at_largest_rung["PL-0001"]
    assert at_largest_rung["CH-0002"] == ()
    assert at_largest_rung["PL-0003"] == ()


def test_the_shortcut_check_needs_the_queries(
    fixture_root: Path, store_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["--corpus", "fixture", "--data-root", str(fixture_root)]
    output = ["--output", str(tmp_path / "shortcut_check.json")]

    with pytest.raises(SystemExit) as refused:
        main(["gold", "shortcuts", *arguments, "--store-root", str(store_root), *output])

    assert refused.value.code == 2
    assert "needs --queries" in capsys.readouterr().err
