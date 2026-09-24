"""`gold shortcuts` as a use case: S3 and S4 taken on every stored rung, one rung at a time.

Two nested rungs of an in-memory store. At the small rung only the attack line names the
attacker's address; the large rung adds a benign line naming it too, so the same query leaks at
one rung and not at the other.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.application.shortcut_checks import check_ground_truth_shortcuts
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery
from event_builders import make_event
from query_builders import make_query

SMALL_RUNG_EVENTS = tuple(
    make_event(f"s{position}", f"09:0{position}:00", message="session opened from 10.0.0.5")
    for position in range(8)
) + (
    make_event("a1", "09:08:00", message="login from 203.0.113.44", run_id="r1", step_label="T1"),
    make_event("s8", "09:09:00", message="session opened from 10.0.0.5"),
)
LARGE_RUNG_EVENTS = (
    *SMALL_RUNG_EVENTS,
    make_event("s9", "10:00:00", message="blocked 203.0.113.44 at the firewall"),
    make_event("s10", "10:01:00", message="session opened from 10.0.0.5"),
)
SMALL = CorpusSlice("fixture", rung_size=10, subsample_seed=1, manifest_hash="abc", event_count=10)
LARGE = CorpusSlice("fixture", rung_size=20, subsample_seed=1, manifest_hash="abc", event_count=12)


def store_of_both_rungs() -> InMemoryEventStore:
    store = InMemoryEventStore()
    store.write(SMALL, SMALL_RUNG_EVENTS)
    store.write(LARGE, LARGE_RUNG_EVENTS)
    return store


def asking(
    query_id: str, text: str, minimum_rung: int, corpus_id: str = "fixture"
) -> EvaluationQuery:
    return replace(make_query(query_id, corpus_id=corpus_id, minimum_rung=minimum_rung), text=text)


QUERIES = (
    asking("q1", "Who logged in from 203.0.113.44", minimum_rung=10),
    asking("q2", "Which sessions opened", minimum_rung=20),
    asking("q3", "Who logged in from 203.0.113.44", minimum_rung=10, corpus_id="ait_lds"),
)


def test_every_stored_rung_is_checked_smallest_first(protocol: ProtocolConstants) -> None:
    check = check_ground_truth_shortcuts(store_of_both_rungs(), [LARGE, SMALL], QUERIES, protocol)

    assert check.corpus_id == "fixture"
    assert check.protocol_version == protocol.version
    assert [rung.rung_size for rung in check.rungs] == [10, 20]
    assert check.at_rung(20).corpus_slice == LARGE


def test_s4_reads_the_queries_used_at_each_rung_and_no_others(
    protocol: ProtocolConstants,
) -> None:
    check = check_ground_truth_shortcuts(store_of_both_rungs(), [SMALL, LARGE], QUERIES, protocol)

    assert set(check.at_rung(10).leaked_terms_by_query_id) == {"q1"}
    assert set(check.at_rung(20).leaked_terms_by_query_id) == {"q1", "q2"}


def test_a_term_is_attack_only_at_one_rung_and_not_at_the_next(
    protocol: ProtocolConstants,
) -> None:
    check = check_ground_truth_shortcuts(store_of_both_rungs(), [SMALL, LARGE], QUERIES, protocol)

    assert check.at_rung(10).leaked_terms_by_query_id["q1"] == ("203.0.113.44",)
    assert check.at_rung(20).leaked_terms_by_query_id["q1"] == ()
    assert check.at_rung(20).leaked_terms_by_query_id["q2"] == ()


def test_s3_is_probed_on_each_rung_with_the_protocols_split(protocol: ProtocolConstants) -> None:
    check = check_ground_truth_shortcuts(store_of_both_rungs(), [SMALL, LARGE], QUERIES, protocol)

    assert check.at_rung(10).single_field_probe.train_share == 0.8
    assert check.at_rung(10).single_field_probe.judged_event_count == 2
    assert check.at_rung(20).single_field_probe.judged_event_count == 3


def test_a_check_of_no_rung_is_refused(protocol: ProtocolConstants) -> None:
    with pytest.raises(InvalidConfigurationError, match="at least one stored rung"):
        check_ground_truth_shortcuts(InMemoryEventStore(), [], QUERIES, protocol)


def test_a_rung_the_check_never_took_is_refused_by_name(protocol: ProtocolConstants) -> None:
    check = check_ground_truth_shortcuts(store_of_both_rungs(), [SMALL], QUERIES, protocol)

    with pytest.raises(InvalidConfigurationError, match="covers rungs \\[10\\], not 20"):
        check.at_rung(20)
