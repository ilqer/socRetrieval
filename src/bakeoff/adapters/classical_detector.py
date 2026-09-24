"""C1: a supervised classical detector, fitted on the rung it is judged on (protocol §3 r40).

The control exists to answer one question — how much of the benchmark a random forest on counted
messages already solves — so everything about it is the protocol's: a forest of a hundred trees
with sqrt features, message-count vectors over session windows, and a chronological split. What
is left here is the wiring.

It is judged on the mode-E cases, which the case draw takes from the reporting split wherever in
time they fall, and on AIT-LDS every 1k case falls on the split's earlier side. So each case is
judged by a forest fitted on the earlier side cut back to the windows that opened before the
case's own (`WindowedRung.windows_to_fit_for`), and never on a window a reporting query is
anchored in. A supervised control scored on its own training data, or on the neighbours after
it, is not a floor, it is a leak, and reporting one as the other would make every arm that beats
it look worse than it is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.application.control_registry import ControlDependencies, register_control
from bakeoff.application.ports import Classifier, Detector
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.session_features import SessionWindow, WindowedRung
from bakeoff.domain.shortcut_check import SINGLE_FIELD_ACCURACY_PATH, contaminated_field_names
from bakeoff.domain.verdicts import GenerationResult, Verdict, VerdictClassification

CONTROL_ID = "c1_classical"
OPTIONS_PATH = "controls.c1_classical"


class ClassicalDetector:
    """Fills `Detector`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(
        self, dependencies: ControlDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
        self._protocol = dependencies.protocol
        protocol = self._protocol
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._options = options
        self._new_classifier = dependencies.new_classifier
        self._model_version = dependencies.new_classifier(options).model_id
        self._train_share = _train_share(protocol)
        self._session_key_names = protocol.require_texts("chunking.session_window_key")
        self._inactivity_split = protocol.require_integer(
            "chunking.session_inactivity_split_minutes"
        )
        self._rung: WindowedRung | None = None
        self._window_by_event_id: dict[str, SessionWindow] = {}
        self._held_out_window_ids: frozenset[str] = frozenset()
        self._classifier_by_fitted_window_ids: dict[tuple[str, ...], Classifier] = {}
        self._contaminated_field_names: tuple[str, ...] = ()
        self._preparation_finding = ""

    @property
    def control_id(self) -> str:
        return CONTROL_ID

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def contaminated_field_names(self) -> tuple[str, ...]:
        """Run and reported, never assumed to pass (phase 5 gate).

        A field that predicts the label on its own contaminates any control fed it. The check is
        reported rather than acted on, because the protocol keeps flagged strata in the table
        with and without them rather than deleting either.
        """
        return self._contaminated_field_names

    @property
    def preparation_finding(self) -> str:
        self._prepared()
        return self._preparation_finding

    def prepare(
        self, corpus_slice: CorpusSlice, reporting_queries: Sequence[EvaluationQuery]
    ) -> None:
        events = tuple(self._event_store.read(corpus_slice))
        rung = WindowedRung.of(events, self._session_key_names, self._inactivity_split)
        earlier_side, _later_side = rung.chronological_split(self._train_share)
        self._window_by_event_id = {
            event_id: window for window in rung.windows for event_id in window.event_ids
        }
        self._held_out_window_ids = frozenset(
            window.window_id
            for query in reporting_queries
            if (window := self._window_by_event_id.get(query.anchor.event_id)) is not None
        )
        self._classifier_by_fitted_window_ids = {}
        self._contaminated_field_names = contaminated_field_names(events, self._protocol)
        self._preparation_finding = self._describe_preparation(rung, earlier_side)
        self._rung = rung

    def decide(self, query: EvaluationQuery) -> GenerationResult:
        rung = self._prepared()
        window = self._window_by_event_id.get(query.anchor.event_id)
        if window is None:
            # Below its minimum rung a query's anchor may be absent. Abstaining is the honest
            # answer; inventing a classification from no window would not be one.
            return self._result(query, _abstained(), self._clock.monotonic_seconds())
        classifier = self._classifier_fitted_before(rung, window, query)
        started_at = self._clock.monotonic_seconds()
        [is_attack] = classifier.predict_is_attack(rung.vectors_of([window]))
        return self._result(query, _called(window, is_attack=is_attack), started_at)

    def _classifier_fitted_before(
        self, rung: WindowedRung, window: SessionWindow, query: EvaluationQuery
    ) -> Classifier:
        """A forest fitted on what the protocol lets C1 learn before this window opened.

        One per distinct set of windows, since cases anchored in one window, or on the later
        side, share it. The fit is not timed: like an index build it happens before the case,
        and the latency a case reports is the call it cost.
        """
        fitted_on = rung.windows_to_fit_for(window, self._train_share, self._held_out_window_ids)
        if not fitted_on:
            raise InvalidConfigurationError(
                f"{query.query_id} is anchored in window {window.window_id}, and no window on "
                "C1's fitted side opened before it outside the reporting split. A forest fitted "
                "on nothing would answer every query the same and report that as a measurement"
            )
        fitted_window_ids = tuple(fitted.window_id for fitted in fitted_on)
        classifier = self._classifier_by_fitted_window_ids.get(fitted_window_ids)
        if classifier is None:
            classifier = self._new_classifier(self._options)
            classifier.fit(rung.vectors_of(fitted_on), rung.labels_of(fitted_on))
            self._classifier_by_fitted_window_ids[fitted_window_ids] = classifier
        return classifier

    def _describe_preparation(
        self, rung: WindowedRung, earlier_side: Sequence[SessionWindow]
    ) -> str:
        threshold = self._protocol.require_decimal(SINGLE_FIELD_ACCURACY_PATH)
        flagged = ", ".join(self._contaminated_field_names) or "no field"
        held_out_count = sum(
            1 for window in earlier_side if window.window_id in self._held_out_window_ids
        )
        return (
            f"shortcut check flags {flagged} (single-field accuracy above {threshold}); "
            f"fitted per case on whichever of the {len(earlier_side)} earlier of "
            f"{len(rung.windows)} session windows opened before it, less the {held_out_count} a "
            "reporting query is anchored in"
        )

    def _result(
        self, query: EvaluationQuery, verdict: Verdict, started_at: float
    ) -> GenerationResult:
        """No tokens, because no model read any: the cost of this control is not a token cost."""
        return GenerationResult(
            query_id=query.query_id,
            verdict=verdict,
            input_token_count=0,
            output_token_count=0,
            generation_latency_ms=(self._clock.monotonic_seconds() - started_at) * 1000.0,
            provider=CONTROL_ID,
            model_version=self._model_version,
        )

    def _prepared(self) -> WindowedRung:
        if self._rung is None:
            raise IndexBuildError(f"{CONTROL_ID}: decide before prepare; nothing has been fitted")
        return self._rung


@register_control(CONTROL_ID)
def build_classical_detector(
    dependencies: ControlDependencies, options: Mapping[str, ProtocolValue]
) -> Detector:
    return ClassicalDetector(dependencies, options)


def _called(window: SessionWindow, *, is_attack: bool) -> Verdict:
    """Cites the window it read, which is the whole of what it looked at.

    The answer set is the window's events when it calls an attack and empty otherwise, so the
    verdict says what it is claiming rather than only how it is classifying. Only the false
    negative and false positive columns are read for this control (BUILD-PLAN phase 5).
    """
    return Verdict(
        classification=VerdictClassification.MALICIOUS
        if is_attack
        else VerdictClassification.BENIGN,
        confidence=1.0,
        cited_event_ids=window.event_ids,
        answer_set=window.event_ids if is_attack else (),
        rationale=f"session window {window.window_id} of {len(window.event_ids)} events",
        has_abstained=False,
    )


def _abstained() -> Verdict:
    return Verdict(
        classification=VerdictClassification.BENIGN,
        confidence=0.0,
        cited_event_ids=(),
        answer_set=(),
        rationale="the anchor is not in this rung",
        has_abstained=True,
    )


def _train_share(protocol: ProtocolConstants) -> float:
    """Read off `controls.c1_classical.split` rather than written here a second time.

    The protocol spells the split as `chronological_80_20`, so the number lives there and this
    reads it. A protocol that changes the split and a control that did not would disagree
    silently, which is the one failure a constant in two places always eventually produces.
    """
    options = protocol.require_mapping(OPTIONS_PATH)
    spelled = str(options.get("split", ""))
    parts = spelled.split("_")
    if len(parts) != 3 or parts[0] != "chronological" or not parts[1].isdigit():
        raise InvalidConfigurationError(
            f"{OPTIONS_PATH}.split reads {spelled!r}; "
            "C1 needs it spelled chronological_<train>_<test>"
        )
    return int(parts[1]) / 100.0
