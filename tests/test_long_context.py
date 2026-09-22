"""A0's two decisions, apart from the arm that acts on them.

Both are measurements rather than wiring: whether the rung fits the window is a number compared
against a number, and what to send when it does not is a compaction of the rung. Neither may be
guessed, so most of what is asserted here is a refusal.
"""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.long_context import (
    ContextBudget,
    LongContextDecision,
    template_row_text,
    template_table,
)
from event_builders import make_event


def budget(window: int = 1000, prompt: int = 100, output: int = 400) -> ContextBudget:
    return ContextBudget(
        context_window_tokens=window, prompt_overhead_tokens=prompt, reserved_output_tokens=output
    )


def test_the_corpus_gets_what_the_prompt_and_the_reserved_output_leave() -> None:
    assert budget(window=1000, prompt=100, output=400).for_corpus == 500


def test_a_window_smaller_than_its_own_prompt_and_output_is_refused() -> None:
    """Not an ineligible corpus. Reporting it as one would read as a finding about the corpus
    when it is a model and a prompt that cannot be run together at all."""
    with pytest.raises(InvalidConfigurationError):
        budget(window=500, prompt=100, output=400)


def test_a_negative_window_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError):
        budget(window=-1)


def test_a_rung_inside_the_budget_is_eligible() -> None:
    decision = LongContextDecision(corpus_tokens=499, budget_tokens=500)

    assert decision.is_eligible
    assert decision.overflow_tokens == 0


def test_a_rung_exactly_filling_the_budget_is_eligible() -> None:
    assert LongContextDecision(corpus_tokens=500, budget_tokens=500).is_eligible


def test_a_rung_over_the_budget_reports_by_how_much() -> None:
    """The overflow is the number the protocol asks to be logged: it says how far the corpus is
    from fitting, which a bare "ineligible" does not."""
    decision = LongContextDecision(corpus_tokens=650, budget_tokens=500)

    assert not decision.is_eligible
    assert decision.overflow_tokens == 150


# t1 is on three events and t2 on one, so the table is ordered by what each stands for.
MINED = (
    make_event("e3", "09:02:00", message="login failed", template_id="t1"),
    make_event("e1", "09:00:00", message="login failed", template_id="t1"),
    make_event("e2", "09:01:00", message="disk full", template_id="t2"),
    make_event("e4", "09:03:00", message="login failed", template_id="t1"),
)


def test_the_table_holds_one_row_per_template_ordered_by_what_it_stands_for() -> None:
    rows = template_table(MINED)

    assert tuple(row.template_id for row in rows) == ("t1", "t2")
    assert tuple(row.occurrence_count for row in rows) == (3, 1)


def test_a_row_stands_for_the_earliest_event_carrying_its_template() -> None:
    """Some exemplar has to be picked and none of them is the answer to anything, so it is picked
    by the clock: a table that varied with the order the store returned would not be a measurement.
    """
    rows = template_table(MINED)

    assert rows[0].exemplar_event_id == "e1"


def test_a_row_reports_the_share_of_the_rung_it_covers() -> None:
    rows = template_table(MINED)

    assert rows[0].share_of_rung == pytest.approx(0.75)
    assert rows[1].share_of_rung == pytest.approx(0.25)


def test_an_unmined_rung_has_no_table_and_is_refused() -> None:
    """With template mining off every event carries no identifier, and grouping on that would
    collapse the whole rung into one row that stands for everything and says nothing."""
    with pytest.raises(InvalidConfigurationError):
        template_table((make_event("e1", "09:00:00"),))


def test_a_partly_mined_rung_is_refused_rather_than_partly_tabled() -> None:
    with pytest.raises(InvalidConfigurationError):
        template_table((MINED[0], make_event("e9", "09:09:00")))


def test_an_empty_rung_has_no_table_and_is_refused() -> None:
    """A table over no events would read as a corpus of no templates rather than as no corpus."""
    with pytest.raises(InvalidConfigurationError):
        template_table(())


def test_a_row_carries_how_many_events_it_stands_for() -> None:
    """Without the count the table reads as a small corpus rather than a compacted one, and a
    model asked how often something happened would answer once."""
    rows = template_table(MINED)

    assert template_row_text("host=a login failed", rows[0]) == "[3x] host=a login failed"
