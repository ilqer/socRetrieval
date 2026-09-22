"""C1: a supervised classical detector, fitted on the rung it is judged on (protocol §3 r40).

The control exists to answer one question — how much of the benchmark a random forest on counted
messages already solves — so everything about it is the protocol's: a forest of a hundred trees
with sqrt features, message-count vectors over session windows, and a chronological split. What
is left here is the wiring.

It is fitted on the earlier windows and judged on the later ones, and it refuses by name to
decide a query anchored in the windows it was fitted on. A supervised control scored on its own
training data is not a floor, it is a leak, and reporting one as the other would make every arm
that beats it look worse than it is.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.application.control_registry import ControlDependencies
from bakeoff.application.ports import Classifier
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.session_features import SessionWindow, WindowedRung
from bakeoff.domain.shortcut_check import contaminated_field_names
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
        self._classifier: Classifier = dependencies.new_classifier(options)
        self._train_share = _train_share(protocol)
        self._session_key_names = protocol.require_texts("chunking.session_window_key")
        self._inactivity_split = protocol.require_integer(
            "chunking.session_inactivity_split_minutes"
        )
        self._rung: WindowedRung | None = None
        self._fitted_window_ids: frozenset[str] = frozenset()
        self._contaminated_field_names: tuple[str, ...] = ()

    @property
    def control_id(self) -> str:
        return CONTROL_ID

    @property
    def contaminated_field_names(self) -> tuple[str, ...]:
        """Run and reported, never assumed to pass (phase 5 gate).

        A field that predicts the label on its own contaminates any control fed it. The check is
        reported rather than acted on, because the protocol keeps flagged strata in the table
        with and without them rather than deleting either.
        """
        return self._contaminated_field_names

    def prepare(self, corpus_slice: CorpusSlice) -> None:
        events = tuple(self._event_store.read(corpus_slice))
        rung = WindowedRung.of(events, self._session_key_names, self._inactivity_split)
        fitted_on, _judged_on = rung.chronological_split(self._train_share)
        self._contaminated_field_names = contaminated_field_names(events, self._protocol)
        self._classifier.fit(rung.vectors_of(fitted_on), rung.labels_of(fitted_on))
        self._fitted_window_ids = frozenset(window.window_id for window in fitted_on)
        self._rung = rung

    def decide(self, query: EvaluationQuery) -> GenerationResult:
        rung = self._prepared()
        started_at = self._clock.monotonic_seconds()
        window = rung.window_holding(query.anchor.event_id)
        if window is None:
            # Below its minimum rung a query's anchor may be absent. Abstaining is the honest
            # answer; inventing a classification from no window would not be one.
            return self._result(query, _abstained(), started_at)
        if window.window_id in self._fitted_window_ids:
            raise InvalidConfigurationError(
                f"{query.query_id} is anchored in a window C1 was fitted on; a supervised "
                "control scored on its own training data reports a leak, not a floor"
            )
        [is_attack] = self._classifier.predict_is_attack(rung.vectors_of([window]))
        return self._result(query, _called(window, is_attack=is_attack), started_at)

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
            model_version=self._classifier.model_id,
        )

    def _prepared(self) -> WindowedRung:
        if self._rung is None:
            raise IndexBuildError(f"{CONTROL_ID}: decide before prepare; nothing has been fitted")
        return self._rung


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
