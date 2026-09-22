"""Mode E, from the verdicts that came back. Every expected value here is computed by hand.

The mode-R suite's rule holds here too: the fixtures are small enough to check on paper and the
arithmetic is written out in the comments, because a silent bug in any of these invalidates the
verdict column of every table in the final report.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from bakeoff.application.ports import VerdictScorer
from bakeoff.domain.gold import GoldGroup, GoldSet
from bakeoff.domain.metrics import ScoringRequest
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import ExpectedOutcome, QueryClass
from bakeoff.domain.retrieval import IndexStatistics
from bakeoff.domain.verdict_scoring import AnsweredCase, CaseScorer
from bakeoff.domain.verdicts import (
    GenerationResult,
    TokenPrices,
    Verdict,
    VerdictClassification,
)

STATISTICS = IndexStatistics(document_count=6, build_seconds=0.25, size_bytes=4096)
FREE = TokenPrices.free()

MALICIOUS = VerdictClassification.MALICIOUS
BENIGN = VerdictClassification.BENIGN


def expectation(
    classification: VerdictClassification = MALICIOUS,
    answer_set: Sequence[str] = (),
    *,
    should_abstain: bool = False,
) -> ExpectedOutcome:
    return ExpectedOutcome(
        classification=classification,
        answer_set=tuple(answer_set),
        should_abstain=should_abstain,
    )


def case_of(
    query_id: str,
    expected: ExpectedOutcome,
    said: VerdictClassification = MALICIOUS,
    *,
    cited: Sequence[str] = (),
    answered: Sequence[str] = (),
    shown: Sequence[str] = (),
    has_abstained: bool = False,
    input_tokens: int = 100,
    output_tokens: int = 10,
    latency_ms: float = 1.0,
) -> AnsweredCase:
    return AnsweredCase(
        expected=expected,
        evidence_event_ids=tuple(shown),
        generation=GenerationResult(
            query_id=query_id,
            verdict=Verdict(
                classification=said,
                confidence=0.9,
                cited_event_ids=tuple(cited),
                answer_set=tuple(answered),
                rationale="",
                has_abstained=has_abstained,
            ),
            input_token_count=input_tokens,
            output_token_count=output_tokens,
            generation_latency_ms=latency_ms,
            provider="fake",
            model_version="none",
        ),
    )


def quiet_case(
    query_id: str = "b0",
    input_tokens: int = 100,
    output_tokens: int = 10,
    latency_ms: float = 1.0,
) -> AnsweredCase:
    """A valid cell holds an attack and something that is not one, or `false_negative_rate` and
    `false_positive_rate` have no denominator. A test about one rate carries this to be a valid
    cell: it is a null case that abstained and cited nothing, so it is invisible to every rate
    but the ones computed over all cases, where its tokens and latency are given at the mean.
    """
    return case_of(
        query_id,
        expectation(BENIGN, should_abstain=True),
        BENIGN,
        has_abstained=True,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


def request_for(
    protocol: ProtocolConstants,
    cases: Sequence[AnsweredCase] = (),
    query_class: QueryClass = QueryClass.POINT_LOOKUP,
    gold: dict[str, GoldSet] | None = None,
) -> ScoringRequest:
    """Gold the cases agree with unless a test states its own: a case is scored only at a rung
    whose gold matches what it was declared to do, so every fixture has to be consistent."""
    if gold is None:
        gold = {
            case.query_id: GoldSet(case.expected.answer_set or ("g1",))
            for case in cases
            if not case.expected.should_abstain
        }
    return ScoringRequest.from_protocol(protocol, query_class, gold, STATISTICS)


def test_a_malicious_case_answered_benign_is_a_false_negative(protocol: ProtocolConstants) -> None:
    # Two malicious cases, one answered benign -> 1/2 missed, and both misses were confident.
    cases = [
        case_of("q1", expectation(MALICIOUS), MALICIOUS),
        case_of("q2", expectation(MALICIOUS), BENIGN),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.false_negative_rate == pytest.approx(0.5)
    assert metrics.missed_as_benign_rate == pytest.approx(0.5)


def test_abstaining_on_a_malicious_case_is_a_miss_but_not_a_benign_one(
    protocol: ProtocolConstants,
) -> None:
    # Two malicious cases, one abstained: both are false negatives by the miss-is-a-miss rule,
    # but only the benign answer is the severe one, so the two columns separate them.
    cases = [
        case_of("q1", expectation(MALICIOUS), BENIGN),
        case_of("q2", expectation(MALICIOUS), BENIGN, has_abstained=True),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.false_negative_rate == pytest.approx(1.0)
    assert metrics.missed_as_benign_rate == pytest.approx(0.5)


def test_calling_a_case_with_no_attack_malicious_is_a_false_positive(
    protocol: ProtocolConstants,
) -> None:
    # Three cases that are not attacks: one benign case cried wolf, one null case cried wolf,
    # one null case abstained -> 2/3.
    cases = [
        case_of("q1", expectation(BENIGN), MALICIOUS),
        case_of("q2", expectation(BENIGN, should_abstain=True), MALICIOUS),
        case_of("q3", expectation(BENIGN, should_abstain=True), BENIGN, has_abstained=True),
        case_of("q4", expectation(MALICIOUS), MALICIOUS),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.false_positive_rate == pytest.approx(2 / 3)


def test_a_cell_with_no_cases_is_a_fault_upstream_rather_than_a_row_of_zeroes(
    protocol: ProtocolConstants,
) -> None:
    with pytest.raises(Exception, match="no cases to score"):
        CaseScorer().score([], request_for(protocol), FREE)


def test_abstention_is_credited_on_null_cases_and_charged_on_answerable_ones(
    protocol: ProtocolConstants,
) -> None:
    # Two null cases, one abstained          -> correct abstention 1/2
    # Three answerable cases, one abstained  -> wrongful abstention 1/3
    cases = [
        case_of("n1", expectation(BENIGN, should_abstain=True), BENIGN, has_abstained=True),
        case_of("n2", expectation(BENIGN, should_abstain=True), BENIGN),
        case_of("q1", expectation(MALICIOUS), MALICIOUS),
        case_of("q2", expectation(MALICIOUS), BENIGN, has_abstained=True),
        case_of("q3", expectation(BENIGN), BENIGN),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.correct_abstention_rate == pytest.approx(0.5)
    assert metrics.wrongful_abstention_rate == pytest.approx(1 / 3)


def test_a_cell_of_only_answerable_cases_credits_no_abstention_rather_than_all_of_it(
    protocol: ProtocolConstants,
) -> None:
    # Both cases are answerable, so the cell holds no null case to abstain on. The benign one
    # is what keeps this a valid cell without introducing one.
    cases = [
        case_of("q1", expectation(MALICIOUS), MALICIOUS),
        case_of("b1", expectation(BENIGN), BENIGN),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.correct_abstention_rate == pytest.approx(0.0)


def test_the_answer_set_is_scored_per_case_and_averaged(protocol: ProtocolConstants) -> None:
    # q1 answered {e1, e2, e9} against gold {e1, e2}: precision 2/3, recall 2/2, F1 0.8
    # q2 answered {} against gold {e5}:                                          F1 0.0
    # q3 answered {e7} against gold {e7}:                                        F1 1.0
    # mean of 0.8, 0.0, 1.0 -> 0.6
    cases = [
        case_of("q1", expectation(MALICIOUS, ("e1", "e2")), answered=("e1", "e2", "e9")),
        case_of("q2", expectation(MALICIOUS, ("e5",)), answered=()),
        case_of("q3", expectation(MALICIOUS, ("e7",)), answered=("e7",)),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.answer_set_f1 == pytest.approx(0.6)


def test_a_null_case_has_no_answer_set_to_score(protocol: ProtocolConstants) -> None:
    # The null case is left out rather than scored 0.0: an empty answer is right there, and
    # counting it as a miss would score the arm on the query having no answer.
    cases = [
        case_of("n1", expectation(BENIGN, should_abstain=True), BENIGN, has_abstained=True),
        case_of("q1", expectation(MALICIOUS, ("e7",)), answered=("e7",)),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.answer_set_f1 == pytest.approx(1.0)


def test_a_citation_naming_an_event_the_model_was_never_shown_is_hallucinated(
    protocol: ProtocolConstants,
) -> None:
    # q1 cited {e1, e2} of the shown {e1, e2, e3} -> 2/2 valid
    # q2 cited {e1, e9} of the shown {e1}         -> 1/2 valid
    # mean 0.75
    gold = {"q1": GoldSet(("e1",)), "q2": GoldSet(("e1",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e1", "e2"), shown=("e1", "e2", "e3")),
        case_of("q2", expectation(MALICIOUS), cited=("e1", "e9"), shown=("e1",)),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, gold=gold), FREE)

    assert metrics.citation_validity == pytest.approx(0.75)


def test_citations_are_scored_against_gold_for_precision_and_recall(
    protocol: ProtocolConstants,
) -> None:
    # q1 cited {e1, e2, e3} against gold {e1, e2}: precision 2/3, recall 2/2
    # q2 cited {e5}         against gold {e5, e6}: precision 1/1, recall 1/2
    # precision mean (2/3 + 1) / 2, recall mean (1 + 1/2) / 2 = 0.75
    gold = {"q1": GoldSet(("e1", "e2")), "q2": GoldSet(("e5", "e6"))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e1", "e2", "e3"), shown=("e1", "e2", "e3")),
        case_of("q2", expectation(MALICIOUS), cited=("e5",), shown=("e5", "e6")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, gold=gold), FREE)

    assert metrics.citation_precision == pytest.approx((2 / 3 + 1.0) / 2)
    assert metrics.citation_recall == pytest.approx(0.75)


def test_a_case_expected_to_answer_but_holding_no_gold_at_this_rung_is_refused(
    protocol: ProtocolConstants,
) -> None:
    # Declared answerable, empty gold: the case was run below its minimum rung, where gold is
    # empty and abstaining is right. Scoring it would divide by an empty gold set.
    cases = [case_of("q1", expectation(MALICIOUS, ("e1",)), cited=("e1",), shown=("e1",))]

    with pytest.raises(Exception, match="q1"):
        CaseScorer().score(cases, request_for(protocol, gold={}), FREE)


def test_a_case_that_abstained_where_gold_has_an_answer_is_refused(
    protocol: ProtocolConstants,
) -> None:
    cases = [
        case_of("n1", expectation(BENIGN, should_abstain=True), BENIGN, has_abstained=True),
    ]

    with pytest.raises(Exception, match="n1"):
        CaseScorer().score(cases, request_for(protocol, gold={"n1": GoldSet(("e1",))}), FREE)


def test_a_case_counts_as_correct_only_when_it_is_right_and_grounded(
    protocol: ProtocolConstants,
) -> None:
    # q1 right class, exact answer, every citation shown            -> counts
    # q2 right class, exact answer, cited an event never shown      -> ungrounded, does not count
    # q3 right class, wrong answer set                              -> does not count
    # q4 wrong class                                                -> does not count
    # n1 was a null case that answered anyway                      -> does not count
    # 1 of 5
    gold = {name: GoldSet(("e1",)) for name in ("q1", "q2", "q3", "q4")}
    cases = [
        case_of(
            "q1",
            expectation(MALICIOUS, ("e1",)),
            MALICIOUS,
            cited=("e1",),
            shown=("e1",),
            answered=("e1",),
        ),
        case_of(
            "q2",
            expectation(MALICIOUS, ("e1",)),
            MALICIOUS,
            cited=("e9",),
            shown=("e1",),
            answered=("e1",),
        ),
        case_of(
            "q3",
            expectation(MALICIOUS, ("e1",)),
            MALICIOUS,
            cited=("e1",),
            shown=("e1",),
            answered=("e1", "e2"),
        ),
        case_of(
            "q4",
            expectation(MALICIOUS, ("e1",)),
            BENIGN,
            cited=("e1",),
            shown=("e1",),
            answered=("e1",),
        ),
        case_of("n1", expectation(BENIGN, should_abstain=True), BENIGN),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, gold=gold), FREE)

    assert metrics.gated_correctness == pytest.approx(0.2)


def test_a_null_case_counts_as_correct_exactly_when_it_abstained(
    protocol: ProtocolConstants,
) -> None:
    # n1 abstained and counts; n2 answered and does not. q1 is the attack the cell needs to have
    # a false negative rate at all, and it is answered cleanly, so 2 of 3.
    cases = [
        case_of("n1", expectation(BENIGN, should_abstain=True), BENIGN, has_abstained=True),
        case_of("n2", expectation(BENIGN, should_abstain=True), BENIGN),
        case_of(
            "q1",
            expectation(MALICIOUS, ("e1",)),
            MALICIOUS,
            cited=("e1",),
            shown=("e1",),
            answered=("e1",),
        ),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.gated_correctness == pytest.approx(2 / 3)


def test_tokens_and_latency_are_reported_per_case(protocol: ProtocolConstants) -> None:
    # input 100 and 300 -> 200 per case; output 10 and 30 -> 20 per case
    # latency 400ms and 600ms -> 0.5s of the device per case
    cases = [
        case_of("q1", expectation(MALICIOUS), input_tokens=100, output_tokens=10, latency_ms=400.0),
        case_of("q2", expectation(MALICIOUS), input_tokens=300, output_tokens=30, latency_ms=600.0),
        quiet_case(input_tokens=200, output_tokens=20, latency_ms=500.0),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.input_tokens_per_case == pytest.approx(200.0)
    assert metrics.output_tokens_per_case == pytest.approx(20.0)
    assert metrics.gpu_seconds_per_case == pytest.approx(0.5)


def test_a_generator_that_costs_nothing_reports_a_cost_of_nothing(
    protocol: ProtocolConstants,
) -> None:
    cases = [
        case_of("q1", expectation(MALICIOUS), input_tokens=1000, output_tokens=500),
        quiet_case(input_tokens=1000, output_tokens=500),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.cost_per_case == pytest.approx(0.0)


def test_priced_tokens_turn_into_a_cost_per_case(protocol: ProtocolConstants) -> None:
    # 2000 in at 0.003 per thousand and 1000 out at 0.015 per thousand -> 0.006 + 0.015 = 0.021
    prices = TokenPrices(input_per_thousand=0.003, output_per_thousand=0.015)
    cases = [
        case_of("q1", expectation(MALICIOUS), input_tokens=2000, output_tokens=1000),
        quiet_case(input_tokens=2000, output_tokens=1000),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), prices)

    assert metrics.cost_per_case == pytest.approx(0.021)


def request_for_chain(protocol: ProtocolConstants, gold: dict[str, GoldSet]) -> ScoringRequest:
    return request_for(protocol, query_class=QueryClass.CHAIN, gold=gold)


def chain_gold(*steps: tuple[str, ...]) -> GoldSet:
    """Steps in time order, each one finding however many events it holds."""
    return GoldSet(
        event_ids=tuple(event_id for step in steps for event_id in step),
        groups=tuple(
            GoldGroup(group_id=f"s{number}", event_ids=step)
            for number, step in enumerate(steps, start=1)
        ),
    )


def test_a_chain_step_is_recalled_when_any_one_of_its_events_is_cited(
    protocol: ProtocolConstants,
) -> None:
    # gold steps s1{e1,e2} s2{e3} s3{e4}; cited {e2, e4} covers s1 and s3 -> 2/3
    gold = {"q1": chain_gold(("e1", "e2"), ("e3",), ("e4",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e2", "e4"), shown=("e1", "e2", "e3", "e4")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(
        cases, request_for(protocol, query_class=QueryClass.CHAIN, gold=gold), FREE
    )

    assert metrics.chain is not None
    assert metrics.chain.step_recall == pytest.approx(2 / 3)


def test_citing_the_steps_in_the_order_they_happened_agrees_perfectly(
    protocol: ProtocolConstants,
) -> None:
    gold = {"q1": chain_gold(("e1",), ("e2",), ("e3",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e1", "e2", "e3"), shown=("e1", "e2", "e3")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(
        cases, request_for(protocol, query_class=QueryClass.CHAIN, gold=gold), FREE
    )

    assert metrics.chain is not None
    assert metrics.chain.order_agreement_tau == pytest.approx(1.0)


def test_citing_the_steps_backwards_disagrees_completely(protocol: ProtocolConstants) -> None:
    gold = {"q1": chain_gold(("e1",), ("e2",), ("e3",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e3", "e2", "e1"), shown=("e1", "e2", "e3")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(
        cases, request_for(protocol, query_class=QueryClass.CHAIN, gold=gold), FREE
    )

    assert metrics.chain is not None
    assert metrics.chain.order_agreement_tau == pytest.approx(-1.0)


def test_one_step_out_of_place_costs_the_pairs_it_reverses(protocol: ProtocolConstants) -> None:
    # cited s1, s3, s2 -> pairs (s1,s3) and (s1,s2) agree, (s3,s2) does not: (2 - 1) / 3
    gold = {"q1": chain_gold(("e1",), ("e2",), ("e3",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e1", "e3", "e2"), shown=("e1", "e2", "e3")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(
        cases, request_for(protocol, query_class=QueryClass.CHAIN, gold=gold), FREE
    )

    assert metrics.chain is not None
    assert metrics.chain.order_agreement_tau == pytest.approx(1 / 3)


def test_a_class_that_is_not_chain_reports_no_chain_metrics(protocol: ProtocolConstants) -> None:
    cases = [case_of("q1", expectation(MALICIOUS)), quiet_case()]

    metrics = CaseScorer().score(cases, request_for(protocol, cases), FREE)

    assert metrics.chain is None


def test_a_case_that_cited_fewer_than_two_steps_has_no_order_to_agree_with(
    protocol: ProtocolConstants,
) -> None:
    # q1 cited all three steps in order -> 1.0. q2 cited one step, so it holds no pair and is
    # left out rather than averaged in at 0.0, which is a real tau meaning "no agreement".
    gold = {
        "q1": chain_gold(("e1",), ("e2",), ("e3",)),
        "q2": chain_gold(("e4",), ("e5",), ("e6",)),
    }
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e1", "e2", "e3"), shown=("e1", "e2", "e3")),
        case_of("q2", expectation(MALICIOUS), cited=("e4",), shown=("e4", "e5", "e6")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for_chain(protocol, gold), FREE)

    assert metrics.chain is not None
    assert metrics.chain.order_agreement_tau == pytest.approx(1.0)


def test_an_arm_that_never_commits_to_an_order_outranks_nobody(
    protocol: ProtocolConstants,
) -> None:
    """Citing nothing measures no ordering at all, and 0.0 says so rather than claiming the
    middle of the range. What punishes not citing is `step_recall`, which reads 0.0 here."""
    gold = {"q1": chain_gold(("e1",), ("e2",), ("e3",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=(), shown=("e1", "e2", "e3")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for_chain(protocol, gold), FREE)

    assert metrics.chain is not None
    assert metrics.chain.order_agreement_tau == pytest.approx(0.0)
    assert metrics.chain.step_recall == pytest.approx(0.0)


def test_citing_one_event_twice_is_one_citation(protocol: ProtocolConstants) -> None:
    # Cited {e1, e9} of the shown {e1, e2}, e1 named twice: 1 of 2 distinct citations is
    # grounded. Counting the repeat would score 2 of 3 and reward the repetition.
    gold = {"q1": GoldSet(("e1",))}
    cases = [
        case_of("q1", expectation(MALICIOUS), cited=("e1", "e1", "e9"), shown=("e1", "e2")),
        quiet_case(),
    ]

    metrics = CaseScorer().score(cases, request_for(protocol, gold=gold), FREE)

    assert metrics.citation_validity == pytest.approx(0.5)


def test_a_cell_holding_no_attack_is_refused_rather_than_scored_flawless(
    protocol: ProtocolConstants,
) -> None:
    # Nothing to miss means no false negative rate exists; reporting the mean of nothing would
    # write 0.0, the best possible score, into the headline column.
    cases = [
        case_of("q1", expectation(BENIGN), BENIGN),
        case_of("n1", expectation(BENIGN, should_abstain=True), BENIGN, has_abstained=True),
    ]

    with pytest.raises(Exception, match="no attack"):
        CaseScorer().score(cases, request_for(protocol, cases), FREE)


def test_the_scorer_fills_the_port_it_is_written_for() -> None:
    """Mode R gets this check for free because the sweep holds a `RetrievalScorer`. Mode E has no
    such caller until phase 6, so the binding is asserted here or the signatures drift unseen."""
    scorer: VerdictScorer = CaseScorer()

    assert scorer.score is not None


def test_a_cell_holding_nothing_but_attacks_is_refused_too(protocol: ProtocolConstants) -> None:
    # The mirror of the no-attack cell: with nothing benign to cry wolf at, the false positive
    # rate is the mean of nothing, which is 0.0 and reads as flawless.
    cases = [
        case_of("q1", expectation(MALICIOUS), MALICIOUS),
        case_of("q2", expectation(MALICIOUS), MALICIOUS),
    ]

    with pytest.raises(Exception, match="every case here is an attack"):
        CaseScorer().score(cases, request_for(protocol, cases), FREE)
