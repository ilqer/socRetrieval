"""C2: the rules floor, read off the IDS alerts shipped with the corpus (protocol §2 C2).

The floor exists to answer "what does the SOC already catch without any of this?", so it is not
allowed to be clever: an alert either fired in the session the query is anchored in, or it did
not. Default rule sets miss 78.3% of attack steps — 155 of 198 — and that number is the point of
the control. Making it smarter would raise the floor and flatter every arm measured against it.

**Which events are alerts is the corpus's fact, not this module's.** The source systems that
carry them are named in the control's options, with no default: every corpus spells its IDS
differently, and a guessed spelling would silently match nothing and report a floor of zero
missed attacks, which reads as a perfect rule set rather than as a misconfiguration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.application.control_registry import ControlDependencies, register_control
from bakeoff.application.ports import Detector
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.session_features import WindowedRung
from bakeoff.domain.verdicts import GenerationResult, Verdict, VerdictClassification

CONTROL_ID = "c2_rules_floor"
ALERT_SOURCES_OPTION = "alert_source_systems"


class RulesFloorDetector:
    """Fills `Detector`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(
        self, dependencies: ControlDependencies, options: Mapping[str, ProtocolValue]
    ) -> None:
        protocol = dependencies.protocol
        self._event_store = dependencies.event_store
        self._clock = dependencies.clock
        self._alert_sources = _alert_sources(options)
        self._session_key_names = protocol.require_texts("chunking.session_window_key")
        self._inactivity_split = protocol.require_integer(
            "chunking.session_inactivity_split_minutes"
        )
        self._rung: WindowedRung | None = None
        self._alerted_event_ids: frozenset[str] = frozenset()

    @property
    def control_id(self) -> str:
        return CONTROL_ID

    @property
    def model_version(self) -> str:
        return ",".join(sorted(self._alert_sources))

    @property
    def alerted_event_ids(self) -> frozenset[str]:
        """What the rules actually fired on, so a floor of zero can be told from a floor of none."""
        return self._alerted_event_ids

    @property
    def preparation_finding(self) -> str:
        self._prepared()
        count = len(self._alerted_event_ids)
        found = f"the rung holds {count} alert(s) from {self.model_version}"
        return f"{found}, so no rule fires on any case here" if count == 0 else found

    def prepare(
        self,
        corpus_slice: CorpusSlice,
        reporting_queries: Sequence[EvaluationQuery],  # noqa: ARG002 - nothing here is learned
    ) -> None:
        events = tuple(self._event_store.read(corpus_slice))
        self._alerted_event_ids = frozenset(
            event.event_id for event in events if self._is_alert(event)
        )
        # The same windows C1 reads, so the two controls disagree about the corpus and never
        # about what a session is.
        self._rung = WindowedRung.of(events, self._session_key_names, self._inactivity_split)

    def decide(self, query: EvaluationQuery) -> GenerationResult:
        rung = self._prepared()
        started_at = self._clock.monotonic_seconds()
        window = rung.window_holding(query.anchor.event_id)
        if window is None:
            return self._result(query, _abstained(), started_at)
        fired_on = tuple(
            event_id for event_id in window.event_ids if event_id in self._alerted_event_ids
        )
        return self._result(query, _called(fired_on), started_at)

    def _is_alert(self, event: NormalizedEvent) -> bool:
        return event.source_system in self._alert_sources

    def _result(
        self, query: EvaluationQuery, verdict: Verdict, started_at: float
    ) -> GenerationResult:
        return GenerationResult(
            query_id=query.query_id,
            verdict=verdict,
            input_token_count=0,
            output_token_count=0,
            generation_latency_ms=(self._clock.monotonic_seconds() - started_at) * 1000.0,
            provider=CONTROL_ID,
            model_version=self.model_version,
        )

    def _prepared(self) -> WindowedRung:
        if self._rung is None:
            raise IndexBuildError(f"{CONTROL_ID}: decide before prepare; no alerts have been read")
        return self._rung


@register_control(CONTROL_ID)
def build_rules_floor_detector(
    dependencies: ControlDependencies, options: Mapping[str, ProtocolValue]
) -> Detector:
    return RulesFloorDetector(dependencies, options)


def _called(fired_on: Sequence[str]) -> Verdict:
    """Malicious exactly when a rule fired in the session, citing the alerts it fired on."""
    alerted = bool(fired_on)
    return Verdict(
        classification=VerdictClassification.MALICIOUS if alerted else VerdictClassification.BENIGN,
        confidence=1.0,
        cited_event_ids=tuple(fired_on),
        answer_set=tuple(fired_on),
        rationale=f"{len(fired_on)} rule alerts in the session"
        if alerted
        else "no rule fired in the session",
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


def _alert_sources(options: Mapping[str, ProtocolValue]) -> frozenset[str]:
    """Required, and deliberately without a default.

    `controls.c2_rules_floor` freezes *that* the alerts are the ones shipped with the corpus; no
    constant can name them, because the spelling is a property of the corpus. A guess that
    matched nothing would report a rule set that never fires as one that never misses.
    """
    named = options.get(ALERT_SOURCES_OPTION)
    if named is None:
        raise InvalidConfigurationError(
            f"{CONTROL_ID} needs {ALERT_SOURCES_OPTION}: the source systems this corpus files "
            "its IDS alerts under. There is no default, because a wrong one fires on nothing "
            "and reports a flawless rule set"
        )
    sources: tuple[str, ...]
    if isinstance(named, str):
        sources = (named,)
    elif isinstance(named, tuple):
        sources = tuple(str(source) for source in named)
    else:
        raise InvalidConfigurationError(
            f"{ALERT_SOURCES_OPTION}={named!r} is not a source system or a list of them"
        )
    if not sources or not all(sources):
        raise InvalidConfigurationError(f"{ALERT_SOURCES_OPTION} names no source system")
    return frozenset(sources)
