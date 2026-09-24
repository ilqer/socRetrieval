"""C1: the supervised control, judged on each case by a forest fitted only on what came before it.

Through the fake classifier, so what is checked is the wiring — the windowing, the split, what
each case is judged by, the verdict it emits, and that neither the case, what followed it, nor the
reporting split is ever fitted on. What a forest actually learns belongs on the box against the
real one.
"""

from __future__ import annotations

from collections.abc import Sequence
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
from fake_classifier import MODEL_ID, FakeClassifier
from query_builders import make_query

ATTACK_WINDOWS = frozenset({3, 4, 10})
# Ten windows, one per user an hour apart, so each is its own session. At a chronological 80/20
# e1 to e8 are the earlier side and e9, e10 the later. Attack windows fail a password, the rest
# accept one, so the fake calls a window an attack exactly when an attack window was fitted.
EVENTS = tuple(
    make_event(
        f"e{n}",
        f"{8 + n:02d}:00:00",
        host="h",
        user=f"u{n}",
        message="failed password" if n in ATTACK_WINDOWS else "accepted password",
        run_id="r1" if n in ATTACK_WINDOWS else None,
        step_label="T1110" if n in ATTACK_WINDOWS else None,
    )
    for n in range(1, 11)
)
SLICE = CorpusSlice(
    corpus_id="fixture", rung_size=12, subsample_seed=1, manifest_hash="abc", event_count=10
)
MALICIOUS = VerdictClassification.MALICIOUS
BENIGN = VerdictClassification.BENIGN


class RecordingClassifier(FakeClassifier):
    """The fake, noting how many windows each fit was handed."""

    def __init__(self, fitted_window_counts: list[int]) -> None:
        super().__init__()
        self._fitted_window_counts = fitted_window_counts

    def fit(self, vectors: Sequence[Sequence[float]], labels: Sequence[bool]) -> None:
        self._fitted_window_counts.append(len(vectors))
        super().fit(vectors, labels)


def dependencies_of(
    protocol: ProtocolConstants,
    events: tuple[NormalizedEvent, ...] = EVENTS,
    fitted_window_counts: list[int] | None = None,
) -> ControlDependencies:
    store = InMemoryEventStore()
    store.write(SLICE, events)
    counts = [] if fitted_window_counts is None else fitted_window_counts
    return ControlDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_classifier=lambda _options: RecordingClassifier(counts),
    )


def anchored_on(event_id: str, query_id: str = "q1") -> EvaluationQuery:
    query = make_query(query_id, corpus_id="fixture", minimum_rung=12)
    return replace(query, anchor=replace(query.anchor, event_id=event_id))


def prepared(
    protocol: ProtocolConstants,
    reporting_anchor_ids: Sequence[str] = (),
    fitted_window_counts: list[int] | None = None,
) -> ClassicalDetector:
    control = ClassicalDetector(
        dependencies_of(protocol, fitted_window_counts=fitted_window_counts), {}
    )
    control.prepare(
        SLICE,
        [anchored_on(event_id, f"r{place}") for place, event_id in enumerate(reporting_anchor_ids)],
    )
    return control


def classification_of(control: ClassicalDetector, event_id: str) -> VerdictClassification:
    return control.decide(anchored_on(event_id)).verdict.classification


def test_the_control_names_itself() -> None:
    assert CONTROL_ID == "c1_classical"


def test_deciding_before_preparing_has_nothing_fitted(protocol: ProtocolConstants) -> None:
    control = ClassicalDetector(dependencies_of(protocol), {})

    with pytest.raises(IndexBuildError, match="decide before prepare"):
        control.decide(anchored_on("e10"))


def test_a_case_on_the_later_side_is_judged_by_the_earlier_side(
    protocol: ProtocolConstants,
) -> None:
    control = prepared(protocol)

    assert classification_of(control, "e10") is MALICIOUS
    assert classification_of(control, "e9") is BENIGN


def test_a_case_on_the_earlier_side_is_judged_by_what_came_before_it_and_nothing_after(
    protocol: ProtocolConstants,
) -> None:
    """e3 opens the attack and e4 continues it an hour later. A forest fitted on the whole
    earlier side would have seen e4 and called e3 an attack; judged by e1 and e2 alone, it had
    never seen one. e4 is judged by e1 to e3, and e3 is an attack it has learned."""
    control = prepared(protocol)

    assert classification_of(control, "e3") is BENIGN
    assert classification_of(control, "e4") is MALICIOUS


def test_a_window_a_reporting_query_is_anchored_in_is_never_fitted_on(
    protocol: ProtocolConstants,
) -> None:
    """With e3 and e4 on the reporting side there is no attack left to learn from."""
    fitted_window_counts: list[int] = []
    control = prepared(protocol, ("e3", "e4"), fitted_window_counts)

    assert classification_of(control, "e10") is BENIGN
    assert fitted_window_counts == [6]


def test_a_case_held_out_of_every_fit_is_still_judged(protocol: ProtocolConstants) -> None:
    control = prepared(protocol, ("e4",))

    result = control.decide(anchored_on("e4"))

    assert result.verdict.classification is MALICIOUS
    assert result.verdict.cited_event_ids == ("e4",)


def test_cases_judged_by_the_same_windows_share_one_fit(protocol: ProtocolConstants) -> None:
    fitted_window_counts: list[int] = []
    control = prepared(protocol, fitted_window_counts=fitted_window_counts)

    for event_id in ("e9", "e10", "e10"):
        control.decide(anchored_on(event_id))

    assert fitted_window_counts == [8]


def test_a_case_with_nothing_before_it_to_learn_from_is_refused(
    protocol: ProtocolConstants,
) -> None:
    """A forest fitted on nothing answers every query the same; that is not a measurement."""
    control = prepared(protocol)

    with pytest.raises(InvalidConfigurationError, match="q1 is anchored in window e1"):
        control.decide(anchored_on("e1"))


def test_a_verdict_costs_no_tokens_because_no_model_read_any(
    protocol: ProtocolConstants,
) -> None:
    result = prepared(protocol).decide(anchored_on("e10"))

    assert result.input_token_count == 0
    assert result.output_token_count == 0
    assert result.generation_latency_ms >= 0.0
    assert result.provider == CONTROL_ID


def test_an_anchor_the_rung_does_not_hold_is_abstained_on(
    protocol: ProtocolConstants,
) -> None:
    """Below its minimum rung a query's anchor may be absent; inventing a call would be worse."""
    result = prepared(protocol).decide(anchored_on("absent"))

    assert result.verdict.has_abstained is True
    assert result.verdict.answer_set == ()


def test_calling_an_attack_window_malicious_names_what_it_is_claiming(
    protocol: ProtocolConstants,
) -> None:
    result = prepared(protocol).decide(anchored_on("e10"))

    assert result.verdict.answer_set == ("e10",)
    assert prepared(protocol).decide(anchored_on("e9")).verdict.answer_set == ()


def test_the_shortcut_check_is_run_and_reported_rather_than_assumed(
    protocol: ProtocolConstants,
) -> None:
    """The phase 5 gate. A field that gives the label away contaminates any control fed it:
    here the message is the label, and the check says so beside the verdicts."""
    control = prepared(protocol, ("e3",))

    assert "message" in control.contaminated_field_names
    assert control.preparation_finding.startswith("shortcut check flags ")
    assert "message" in control.preparation_finding
    assert "less the 1 a reporting query is anchored in" in control.preparation_finding


def test_nothing_is_reported_before_anything_was_fitted(protocol: ProtocolConstants) -> None:
    control = ClassicalDetector(dependencies_of(protocol), {})

    with pytest.raises(IndexBuildError):
        _ = control.preparation_finding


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
        ClassicalDetector(dependencies, {}).prepare(tiny, ())


def test_the_control_fills_the_port_it_is_written_for(protocol: ProtocolConstants) -> None:
    control: Detector = ClassicalDetector(
        replace(dependencies_of(protocol), new_classifier=FakeClassifier), {}
    )

    assert control.control_id == CONTROL_ID
    assert control.model_version == MODEL_ID
