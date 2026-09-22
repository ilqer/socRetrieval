"""A0: hand the model the whole rung and let it do the retrieving.

The P3 condition, frozen at `arms.a0_long_context_eligibility`: run it when the corpus and the
prompt fit inside the model's window, log the token count either way, and fall back to a template
table when they do not. It is the arm that tells us whether any of the others are needed at this
scale — 8B models degrade by 85k, closed models hold to 128k, and long context still wins at 248k,
so the answer is a property of the rung and the model together and of nothing else.

Everything A0 measures is measured in `index`. By the time a query arrives there is nothing left
to decide, which is exactly the claim the arm makes: no retrieval step, so no retrieval cost and
no retrieval mistake (BUILD-PLAN phase 3 item 6).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.application.arm_registry import ArmDependencies, register_arm
from bakeoff.application.ports import Retriever
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.hashing import canonical_digest
from bakeoff.domain.long_context import (
    ContextBudget,
    LongContextDecision,
    template_row_text,
    template_table,
)
from bakeoff.domain.protocol import ProtocolValue
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderProfile, render_event
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence

LONG_CONTEXT_ARM_ID = "a0_long_context"

CHRONOLOGICAL = "chronological_by_timestamp"
"""The one ordering this arm can produce. `evidence.ordering` also sweeps `similarity_order`, and
A0 has no similarities to order by: it ranks nothing. Running the clock while the sweep recorded
similarity would report one arm and measure another, so the other setting is refused instead."""

EVIDENCE_SEPARATOR = "\n"
"""What joins the rung into the block the model is handed. It is counted with the rung, because a
separator the count leaves out is a token the window still has to hold."""

UNSELECTED_SCORE = 1.0
"""A0 selects nothing, so every event it hands over is equally handed over. A score that varied
would be a ranking invented in the one arm whose claim is that it does not rank — which is also
why `evidence.ranked_list_depth_mode_r` exempts it from the top-100 list."""


class LongContextArm:
    """Fills `Retriever`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]) -> None:
        protocol = dependencies.protocol
        self._event_store = dependencies.event_store
        self._token_counter = dependencies.new_token_counter(options)
        self._render_profile = RenderProfile.from_protocol(protocol)
        self._options = dict(options)
        self._reserved_output_tokens = protocol.require_integer("generator.max_output_tokens")
        self._protocol_ordering = protocol.require_text("evidence.ordering")
        self._decision: LongContextDecision | None = None
        self._fallback_decision: LongContextDecision | None = None
        self._evidence: tuple[RetrievedEvidence, ...] = ()

    @property
    def arm_id(self) -> str:
        return LONG_CONTEXT_ARM_ID

    @property
    def decision(self) -> LongContextDecision:
        """The rung's token count against the budget, which the protocol asks to be logged.

        Exposed rather than kept: a condition checked privately is a condition reported on trust,
        and this one decides which of two different arms actually ran.
        """
        if self._decision is None:
            raise IndexBuildError(
                f"{LONG_CONTEXT_ARM_ID}: nothing has been measured; index a rung first"
            )
        return self._decision

    @property
    def fallback_decision(self) -> LongContextDecision | None:
        """The template table's own count against the same budget, or None when the rung fitted.

        A table can overflow too. It is reported rather than cut to size: dropping rows would drop
        the rarest templates first, and a rare template is what an attack usually looks like.
        """
        return self._fallback_decision

    def index(self, corpus_slice: CorpusSlice) -> IndexStatistics:
        """Nothing is built. The rung is measured against the window and made into one block."""
        # Cleared first, so a rung that is refused halfway cannot leave the previous rung's
        # evidence standing beside this one's token count.
        self._decision = None
        self._fallback_decision = None
        self._evidence = ()
        self._require_an_ordering_this_arm_can_produce()
        budget = self._budget()
        events = sorted(
            self._event_store.read(corpus_slice),
            key=lambda event: (event.timestamp_utc, event.event_id),
        )
        rendered = [render_event(event, self._render_profile) for event in events]
        decision = LongContextDecision(
            corpus_tokens=self._token_counter.count(EVIDENCE_SEPARATOR.join(rendered)),
            budget_tokens=budget.for_corpus,
        )
        # Both are computed before either is kept, so the pair always describes one rung.
        evidence = (
            self._whole_rung(events, rendered)
            if decision.is_eligible
            else self._compacted(events, budget)
        )
        self._decision = decision
        self._evidence = evidence
        return IndexStatistics(document_count=len(evidence), build_seconds=0.0, size_bytes=0)

    def retrieve(self, query: EvaluationQuery, depth: int) -> RetrievalResult:  # noqa: ARG002
        """The same evidence for every query: A0 does not read the question.

        `depth` is accepted and ignored. `evidence.ranked_list_depth_mode_r` is frozen at 100 for
        every arm except A0, A5 and A6, and cutting this one to a top k would turn the arm whose
        claim is that it selects nothing into a retrieval arm with a very bad ranking function.
        """
        if self._decision is None:
            raise IndexBuildError(
                f"{LONG_CONTEXT_ARM_ID}: retrieve before index; there is nothing to hand over"
            )
        return RetrievalResult(
            query_id=query.query_id,
            arm_id=LONG_CONTEXT_ARM_ID,
            evidence=self._evidence,
            # Zero, and stated rather than timed: there is no retrieval step to time. Reading a
            # clock twice around nothing would put its own jitter into the latency percentiles.
            retrieval_latency_ms=0.0,
            config_hash=self._configuration_digest(),
        )

    def _configuration_digest(self) -> str:
        """What produced this list, stamped on it. The window is part of what produced it: the
        same rung under two windows is long context in one and a template table in the other."""
        return canonical_digest({"arm_id": LONG_CONTEXT_ARM_ID, "options": self._options})[:12]

    def _whole_rung(
        self, events: Sequence[NormalizedEvent], rendered: Sequence[str]
    ) -> tuple[RetrievedEvidence, ...]:
        return tuple(
            RetrievedEvidence(
                event_id=event.event_id,
                rendered_text=text,
                score=UNSELECTED_SCORE,
                rank=rank,
            )
            for rank, (event, text) in enumerate(zip(events, rendered, strict=True), start=1)
        )

    def _compacted(
        self, events: Sequence[NormalizedEvent], budget: ContextBudget
    ) -> tuple[RetrievedEvidence, ...]:
        """One row per mined template, each standing for its earliest event and saying so."""
        rows = template_table(events)
        rendered_by_id = {
            event.event_id: render_event(event, self._render_profile) for event in events
        }
        evidence = tuple(
            RetrievedEvidence(
                event_id=row.exemplar_event_id,
                rendered_text=template_row_text(rendered_by_id[row.exemplar_event_id], row),
                score=row.share_of_rung,
                rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        )
        self._fallback_decision = LongContextDecision(
            corpus_tokens=self._token_counter.count(
                EVIDENCE_SEPARATOR.join(item.rendered_text for item in evidence)
            ),
            budget_tokens=budget.for_corpus,
        )
        return evidence

    def _budget(self) -> ContextBudget:
        return ContextBudget(
            context_window_tokens=self._required("context_window_tokens", "the model's window"),
            prompt_overhead_tokens=self._required(
                "prompt_overhead_tokens", "what the prompt template costs before any evidence"
            ),
            reserved_output_tokens=self._reserved_output_tokens,
        )

    def _required(self, name: str, what_it_is: str) -> int:
        """No default, for C2's reason. A guessed window makes eligibility a fiction, and A0 is
        reported as having run long context on a rung that may never have fitted."""
        value = self._options.get(name)
        if value is None:
            raise InvalidConfigurationError(
                f"{LONG_CONTEXT_ARM_ID} needs {name} — {what_it_is} — and no constant can "
                "supply it: it belongs to the model and the prompt, not to the protocol"
            )
        if isinstance(value, tuple | Mapping | str):
            raise InvalidConfigurationError(f"{name} is a token count, got {value!r}")
        return int(value)

    def _require_an_ordering_this_arm_can_produce(self) -> None:
        asked = str(self._options.get("evidence_ordering") or self._protocol_ordering)
        if asked != CHRONOLOGICAL:
            raise InvalidConfigurationError(
                f"{LONG_CONTEXT_ARM_ID} cannot produce {asked}: it ranks nothing, so it has no "
                f"similarity to order by. The only ordering it has is {CHRONOLOGICAL}"
            )


@register_arm(LONG_CONTEXT_ARM_ID)
def build_long_context_arm(
    dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    return LongContextArm(dependencies, options)
