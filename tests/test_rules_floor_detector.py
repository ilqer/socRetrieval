"""C2: the rules floor. An alert fired in the session, or it did not.

The control's whole value is that it is not clever, so most of these check that it stays that
way: no alert means benign however obvious the attack, and a corpus whose IDS this run cannot
name is a misconfiguration rather than a floor of zero.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.rules_floor_detector import (
    ALERT_SOURCES_OPTION,
    CONTROL_ID,
    RulesFloorDetector,
)
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.control_registry import ControlDependencies
from bakeoff.application.ports import Detector
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import VerdictClassification
from event_builders import make_event
from fake_classifier import FakeClassifier
from query_builders import make_query

# alice's session holds an IDS alert. bob's session holds a labelled attack step and no alert,
# which is the 78.3% of attack steps a default rule set misses.
EVENTS = (
    make_event("a1", "09:00:00", host="h", user="alice", message="ssh login"),
    make_event(
        "a2", "09:01:00", host="h", user="alice", message="ET SCAN", source_system="suricata"
    ),
    make_event("b1", "12:00:00", host="h", user="bob", message="ssh login"),
    make_event(
        "b2", "12:01:00", host="h", user="bob", message="whoami", run_id="r1", step_label="T1033"
    ),
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=4
)
OPTIONS: dict[str, ProtocolValue] = {ALERT_SOURCES_OPTION: ("suricata",)}


def dependencies_of(protocol: ProtocolConstants) -> ControlDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, EVENTS)
    return ControlDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_classifier=FakeClassifier,
    )


def anchored_on(event_id: str) -> EvaluationQuery:
    query = make_query("q1", corpus_id="fixture", minimum_rung=12)
    return replace(query, anchor=replace(query.anchor, event_id=event_id))


def prepared(protocol: ProtocolConstants) -> RulesFloorDetector:
    control = RulesFloorDetector(dependencies_of(protocol), OPTIONS)
    control.prepare(SLICE, ())
    return control


def test_the_control_names_itself() -> None:
    assert CONTROL_ID == "c2_rules_floor"


def test_a_session_a_rule_fired_in_is_called_malicious(protocol: ProtocolConstants) -> None:
    result = prepared(protocol).decide(anchored_on("a1"))

    assert result.verdict.classification is VerdictClassification.MALICIOUS
    assert result.verdict.cited_event_ids == ("a2",)


def test_an_attack_no_rule_fired_on_is_called_benign(protocol: ProtocolConstants) -> None:
    """The floor's whole point: default rules miss 78.3% of attack steps (protocol §2 C2)."""
    result = prepared(protocol).decide(anchored_on("b2"))

    assert result.verdict.classification is VerdictClassification.BENIGN
    assert result.verdict.cited_event_ids == ()


def test_only_the_named_source_systems_count_as_alerts(protocol: ProtocolConstants) -> None:
    control = RulesFloorDetector(dependencies_of(protocol), {ALERT_SOURCES_OPTION: ("wazuh",)})
    control.prepare(SLICE, ())

    assert control.alerted_event_ids == frozenset()
    assert control.decide(anchored_on("a1")).verdict.classification is VerdictClassification.BENIGN


def test_a_run_that_cannot_name_the_corpus_s_ids_is_refused(
    protocol: ProtocolConstants,
) -> None:
    # A guessed spelling matches nothing, and a rule set that never fires reports as one that
    # never misses. That is the one failure this control cannot be allowed to have.
    with pytest.raises(InvalidConfigurationError, match=ALERT_SOURCES_OPTION):
        RulesFloorDetector(dependencies_of(protocol), {})


def test_an_empty_list_of_sources_names_nothing(protocol: ProtocolConstants) -> None:
    with pytest.raises(InvalidConfigurationError, match="names no source system"):
        RulesFloorDetector(dependencies_of(protocol), {ALERT_SOURCES_OPTION: ()})


def test_one_source_may_be_named_on_its_own(protocol: ProtocolConstants) -> None:
    control = RulesFloorDetector(dependencies_of(protocol), {ALERT_SOURCES_OPTION: "suricata"})
    control.prepare(SLICE, ())

    assert control.alerted_event_ids == frozenset({"a2"})


def test_deciding_before_preparing_has_read_no_alerts(protocol: ProtocolConstants) -> None:
    control = RulesFloorDetector(dependencies_of(protocol), OPTIONS)

    with pytest.raises(IndexBuildError, match="decide before prepare"):
        control.decide(anchored_on("a1"))


def test_an_anchor_the_rung_does_not_hold_is_abstained_on(protocol: ProtocolConstants) -> None:
    result = prepared(protocol).decide(anchored_on("absent"))

    assert result.verdict.has_abstained is True


def test_a_verdict_costs_no_tokens_because_no_model_read_any(
    protocol: ProtocolConstants,
) -> None:
    result = prepared(protocol).decide(anchored_on("a1"))

    assert (result.input_token_count, result.output_token_count) == (0, 0)
    assert result.provider == CONTROL_ID


def test_the_control_fills_the_port_it_is_written_for(protocol: ProtocolConstants) -> None:
    control: Detector = RulesFloorDetector(dependencies_of(protocol), OPTIONS)

    assert control.control_id == CONTROL_ID


def test_its_rules_are_named_where_a_generator_s_model_would_be(
    protocol: ProtocolConstants,
) -> None:
    control = RulesFloorDetector(
        dependencies_of(protocol), {ALERT_SOURCES_OPTION: ("zeek", "suricata")}
    )

    assert control.model_version == "suricata,zeek"


def test_what_the_rules_fired_on_is_reported(protocol: ProtocolConstants) -> None:
    assert prepared(protocol).preparation_finding == "the rung holds 1 alert(s) from suricata"


def test_a_rung_its_rules_never_fire_in_is_reported_as_one(protocol: ProtocolConstants) -> None:
    """At the AIT-LDS 1k rung no Suricata alert was drawn: a floor there fires on nothing, and
    that has to read as a fact about the rung rather than as a rule set that never misses."""
    control = RulesFloorDetector(dependencies_of(protocol), {ALERT_SOURCES_OPTION: ("wazuh",)})
    control.prepare(SLICE, ())

    assert control.preparation_finding.endswith("no rule fires on any case here")


def test_nothing_is_reported_before_anything_was_read(protocol: ProtocolConstants) -> None:
    control = RulesFloorDetector(dependencies_of(protocol), OPTIONS)

    with pytest.raises(IndexBuildError):
        _ = control.preparation_finding
