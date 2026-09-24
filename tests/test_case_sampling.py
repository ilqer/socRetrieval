"""Mode E's stratified subset: seeded, proportional, and never without a stratum it could hold."""

from __future__ import annotations

from collections import Counter

from bakeoff.domain.case_sampling import CaseStratum, draw_stratified_cases, stratum_of
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import VerdictClassification
from query_builders import make_query

BENIGN = VerdictClassification.BENIGN


def cases(malicious: int, benign: int, null: int) -> tuple[EvaluationQuery, ...]:
    return (
        *(make_query(f"M{index:02d}") for index in range(malicious)),
        *(make_query(f"B{index:02d}", classification=BENIGN) for index in range(benign)),
        *(
            make_query(f"N{index:02d}", classification=BENIGN, should_abstain=True)
            for index in range(null)
        ),
    )


def strata_of(drawn: tuple[EvaluationQuery, ...]) -> Counter[CaseStratum]:
    return Counter(stratum_of(query) for query in drawn)


def test_each_stratum_keeps_its_share_of_the_draw() -> None:
    # 60 / 30 / 10 of 100, drawn 10: 6 / 3 / 1
    drawn = draw_stratified_cases(cases(60, 30, 10), 10, seed=1, draw_name="cell")

    assert strata_of(drawn) == {
        CaseStratum.ANSWERABLE_MALICIOUS: 6,
        CaseStratum.ANSWERABLE_BENIGN: 3,
        CaseStratum.NULL: 1,
    }


def test_a_small_stratum_is_never_drawn_out_of_the_subset() -> None:
    """The verdict scorer refuses a cell with nothing to miss or nothing to cry wolf at."""
    drawn = draw_stratified_cases(cases(97, 2, 1), 4, seed=1, draw_name="cell")

    assert set(strata_of(drawn)) == set(CaseStratum)
    assert len(drawn) == 4


def test_the_draw_is_the_same_every_time_for_one_seed_and_name() -> None:
    first = draw_stratified_cases(cases(40, 20, 10), 12, seed=7, draw_name="ait_lds/CHAIN/10000")
    second = draw_stratified_cases(cases(40, 20, 10), 12, seed=7, draw_name="ait_lds/CHAIN/10000")

    assert first == second


def test_another_cell_draws_its_own_subset() -> None:
    first = draw_stratified_cases(cases(40, 20, 10), 12, seed=7, draw_name="ait_lds/CHAIN/10000")
    other = draw_stratified_cases(cases(40, 20, 10), 12, seed=7, draw_name="ait_lds/CHAIN/100000")

    assert first != other


def test_asking_for_at_least_every_case_takes_every_case_in_identifier_order() -> None:
    every_case = cases(3, 2, 1)

    drawn = draw_stratified_cases(every_case, 50, seed=1, draw_name="cell")

    assert [query.query_id for query in drawn] == sorted(query.query_id for query in every_case)
