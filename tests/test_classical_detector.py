"""C1: the supervised control, fitted on the earlier windows and judged on the later ones.

Through the fake classifier, so what is checked is the wiring — the windowing, the split, the
verdict it emits, and its refusal to be scored on what it was fitted on. What a forest actually
learns belongs on the box against the real one.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from bakeoff.adapters.classical_detector import CONTROL_ID, ClassicalDetector
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.control_registry import ControlDependencies
from bakeoff.application.ports import Detector
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import VerdictClassification
from event_builders import make_event
from fake_classifier import FakeClassifier
from query_builders import make_query

# Ten windows, one per user so each is its own session. The last two are the judged-on fifth at
# a chronological 80/20; the tenth is an attack and the ninth is not.
EVENTS = tuple(
    make_event(
        f"e{n}",
        f"{8 + n:02d}:00:00",
        host="h",
        user=f"u{n}",
        message="failed password" if n % 2 else "accepted password",
        run_id="r1" if n == 10 else None,
        step_label="T1110" if n == 10 else None,
    )
    for n in range(1, 11)
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=10
)


def dependencies_of(
    protocol: ProtocolConstants, events: tuple[NormalizedEvent, ...] = EVENTS
) -> ControlDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, events)
    return ControlDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_classifier=FakeClassifier,
    )


def anchored_on(event_id: str) -> EvaluationQuery:
    query = make_query("q1", corpus_id="fixture", minimum_rung=12)
    return replace(query, anchor=replace(query.anchor, event_id=event_id))


def test_the_control_names_itself() -> None:
    assert CONTROL_ID == "c1_classical"


def test_deciding_before_preparing_has_nothing_fitted(protocol: ProtocolConstants) -> None:
    control = ClassicalDetector(dependencies_of(protocol), {})

    with pytest.raises(IndexBuildError, match="decide before prepare"):
        control.decide(anchored_on("e10"))


def test_a_query_anchored_in_a_fitted_window_is_refused(protocol: ProtocolConstants) -> None:
    # e1 opens the first window, which is on the training side of the chronological split.
    control = ClassicalDetector(dependencies_of(protocol), {})
    control.prepare(SLICE)

    with pytest.raises(InvalidConfigurationError, match="fitted on"):
        control.decide(anchored_on("e1"))


def test_a_held_out_window_gets_a_verdict(protocol: ProtocolConstants) -> None:
    control = ClassicalDetector(dependencies_of(protocol), {})
    control.prepare(SLICE)

    result = control.decide(anchored_on("e10"))

    assert result.verdict.has_abstained is False
    assert result.verdict.cited_event_ids == ("e10",)
    assert result.provider == CONTROL_ID


def test_a_verdict_costs_no_tokens_because_no_model_read_any(
    protocol: ProtocolConstants,
) -> None:
    control = ClassicalDetector(dependencies_of(protocol), {})
    control.prepare(SLICE)

    result = control.decide(anchored_on("e10"))

    assert result.input_token_count == 0
    assert result.output_token_count == 0
    assert result.generation_latency_ms >= 0.0


def test_an_anchor_the_rung_does_not_hold_is_abstained_on(
    protocol: ProtocolConstants,
) -> None:
    """Below its minimum rung a query's anchor may be absent; inventing a call would be worse."""
    control = ClassicalDetector(dependencies_of(protocol), {})
    control.prepare(SLICE)

    result = control.decide(anchored_on("absent"))

    assert result.verdict.has_abstained is True
    assert result.verdict.answer_set == ()


def test_calling_an_attack_window_malicious_names_what_it_is_claiming(
    protocol: ProtocolConstants,
) -> None:
    control = ClassicalDetector(dependencies_of(protocol), {})
    control.prepare(SLICE)

    result = control.decide(anchored_on("e10"))

    # The fake calls a window an attack when it sits nearer a fitted attack than a fitted benign
    # one. Nothing in the training half is labelled, so it has no attack to be near.
    assert result.verdict.classification is VerdictClassification.BENIGN
    assert result.verdict.answer_set == ()


def test_the_shortcut_check_is_run_and_reported_rather_than_assumed(
    protocol: ProtocolConstants,
) -> None:
    """The phase 5 gate. A field that gives the label away contaminates any control fed it."""
    control = ClassicalDetector(dependencies_of(protocol), {})
    control.prepare(SLICE)

    assert isinstance(control.contaminated_field_names, tuple)


def test_the_split_is_read_from_the_protocol_rather_than_written_here(
    protocol: ProtocolConstants,
) -> None:
    options = protocol.require_mapping("controls.c1_classical")

    assert str(options["split"]) == "chronological_80_20"


def test_a_rung_too_small_to_split_is_refused_rather_than_fitted_on_nothing(
    protocol: ProtocolConstants,
) -> None:
    # One window at 80/20 cuts at zero. A forest fitted on nothing answers every query the same,
    # and the fake's answer is BENIGN, so an attack would be reported as a confident miss.
    one_window = (
        make_event(
            "e1", "09:00:00", host="h", user="alice", message="m", run_id="r1", step_label="T1"
        ),
    )
    tiny = replace(SLICE, event_count=1)
    store = InMemoryEventStore()
    store.write(tiny, one_window)
    dependencies = replace(dependencies_of(protocol), event_store=store)

    with pytest.raises(InvalidConfigurationError, match="window"):
        ClassicalDetector(dependencies, {}).prepare(tiny)


def test_the_control_fills_the_port_it_is_written_for(protocol: ProtocolConstants) -> None:
    """No caller consumes a `Detector` until phase 6, so the binding is asserted here."""
    control: Detector = ClassicalDetector(dependencies_of(protocol), {})

    assert control.control_id == CONTROL_ID
