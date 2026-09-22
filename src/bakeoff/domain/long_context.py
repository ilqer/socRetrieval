"""A0's two decisions: whether the rung fits the model's window, and what to send when it does not.

Both live here rather than in the arm because both are measurements.
`arms.a0_long_context_eligibility` is frozen at `corpus_plus_prompt_within_model_window` and its
source states the rest: log the token count, and fall back to a template table otherwise.

None of the three numbers the budget is made of can be guessed. The window belongs to the model,
the prompt overhead to the prompt template, and only the reserved output is a protocol constant.
A default for either of the first two would make eligibility a fiction: a corpus that appears to
fit would overflow the moment a real prompt was put in front of it, and A0 would be reported as
having run long context when it had not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """What the window leaves for corpus text once the prompt and the reserved output are out."""

    context_window_tokens: int
    prompt_overhead_tokens: int
    reserved_output_tokens: int

    def __post_init__(self) -> None:
        for name, value in (
            ("context_window_tokens", self.context_window_tokens),
            ("prompt_overhead_tokens", self.prompt_overhead_tokens),
            ("reserved_output_tokens", self.reserved_output_tokens),
        ):
            if value < 0:
                raise InvalidConfigurationError(f"{name} cannot be negative, got {value}")
        # A window with no room left for a single event is a model and a prompt that cannot be
        # run together at all. Reporting that as an ineligible corpus would read as a finding
        # about the corpus rather than as the misconfiguration it is.
        if self.for_corpus <= 0:
            raise InvalidConfigurationError(
                f"a context window of {self.context_window_tokens} leaves nothing for the corpus "
                f"once {self.prompt_overhead_tokens} prompt and "
                f"{self.reserved_output_tokens} output tokens are reserved"
            )

    @property
    def for_corpus(self) -> int:
        return (
            self.context_window_tokens - self.prompt_overhead_tokens - self.reserved_output_tokens
        )


@dataclass(frozen=True, slots=True)
class LongContextDecision:
    """The token count the protocol asks to be logged, beside what it was compared against."""

    corpus_tokens: int
    budget_tokens: int

    @property
    def is_eligible(self) -> bool:
        return self.corpus_tokens <= self.budget_tokens

    @property
    def overflow_tokens(self) -> int:
        """How far the rung is from fitting. A bare "ineligible" does not say whether the next
        rung down would have worked or whether the corpus was never in reach of this window."""
        return max(0, self.corpus_tokens - self.budget_tokens)


@dataclass(frozen=True, slots=True)
class TemplateRow:
    """One row of the fallback table: an event that stands for many, and how many."""

    template_id: str
    exemplar_event_id: str
    occurrence_count: int
    share_of_rung: float


def template_table(events: Sequence[NormalizedEvent]) -> tuple[TemplateRow, ...]:
    """The rung compacted to one row per mined template, ordered by what each row stands for.

    Refused rather than approximated when the rung was not mined: every event would carry no
    identifier, and grouping on that collapses the whole corpus into a single row that stands for
    everything and says nothing about it.
    """
    if not events:
        raise InvalidConfigurationError("a template table over no events is not a table")
    unmined = [event.event_id for event in events if event.template_id is None]
    if unmined:
        raise InvalidConfigurationError(
            f"{len(unmined)} events carry no template ({unmined[0]} is the first): the rung was "
            "not template-mined, so there is no table to fall back to"
        )
    # The exemplar is picked by the clock, then by identifier. Taking whichever event the store
    # happened to return first would make the table depend on storage order.
    in_time_order = sorted(events, key=lambda event: (event.timestamp_utc, event.event_id))
    exemplar_by_template: dict[str, str] = {}
    count_by_template: dict[str, int] = {}
    for event in in_time_order:
        template_id = str(event.template_id)
        exemplar_by_template.setdefault(template_id, event.event_id)
        count_by_template[template_id] = count_by_template.get(template_id, 0) + 1
    rows = [
        TemplateRow(
            template_id=template_id,
            exemplar_event_id=exemplar_by_template[template_id],
            occurrence_count=count,
            share_of_rung=count / len(events),
        )
        for template_id, count in count_by_template.items()
    ]
    rows.sort(key=lambda row: (-row.occurrence_count, row.template_id))
    return tuple(rows)


def template_row_text(rendered_exemplar: str, row: TemplateRow) -> str:
    """The exemplar with what it stands for in front of it.

    The count is part of the row because without it the table reads as a small corpus rather than
    a compacted one, and a model asked how often something happened would answer once.
    """
    return f"[{row.occurrence_count}x] {rendered_exemplar}"
