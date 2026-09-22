"""Mode E: what a verdict is worth, per query class, with no model judging another model.

Every computation here is pure and is tested against values worked out by hand, for the same
reason `retrieval_scoring.py` is: these numbers are the research result.

Cases divide two ways, and the division is the whole design. A **null case** has an empty gold set
and the right answer is to abstain (`NullQueryRequiresAbstention`); an **answerable case** has an
answer and abstaining on it is a failure. Each rate is reported over the cases it can be true of
and over no others, because a rate averaged over cases it cannot apply to is not a rate.

**A miss is a miss.** A malicious case that did not come back `MALICIOUS` is a false negative
whether it was answered benign or abstained on: in a SOC both are an attack that was not
escalated, and scoring only answered cases would hand a perfect `false_negative_rate` to an arm
that abstains on everything. The two are not equally bad, so `missed_as_benign_rate` reports the
severe half on its own — an attack confidently waved through, rather than one flagged as unsure.
`false_negative_rate` minus `missed_as_benign_rate` is the share that at least refused to answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.gold import GoldSet
from bakeoff.domain.metrics import ChainVerdictMetrics, ScoringRequest, VerdictMetrics
from bakeoff.domain.queries import ExpectedOutcome, QueryClass
from bakeoff.domain.statistics import mean, order_agreement_tau, percentile_by_nearest_rank
from bakeoff.domain.verdicts import GenerationResult, TokenPrices, VerdictClassification

P50 = 0.50
P95 = 0.95

MALICIOUS = VerdictClassification.MALICIOUS
BENIGN = VerdictClassification.BENIGN


@dataclass(frozen=True, slots=True)
class AnsweredCase:
    """One query put to a generator and the verdict that came back.

    Carries the evidence it was shown, because a citation is valid only against the events that
    were actually in the prompt (`CitationsMustExistInEvidence`): a scorer given verdicts alone
    cannot tell a grounded citation from a hallucinated one.
    """

    expected: ExpectedOutcome
    evidence_event_ids: tuple[str, ...]
    generation: GenerationResult

    @property
    def query_id(self) -> str:
        """Derived, never stored a second time: the two could then disagree."""
        return self.generation.query_id

    @property
    def is_null_case(self) -> bool:
        return self.expected.should_abstain

    @property
    def said_malicious(self) -> bool:
        verdict = self.generation.verdict
        return not verdict.has_abstained and verdict.classification is MALICIOUS

    @property
    def said_benign(self) -> bool:
        verdict = self.generation.verdict
        return not verdict.has_abstained and verdict.classification is BENIGN


class CaseScorer:
    """The mode-E scorer. Fills `VerdictScorer`; it is a Protocol, so nothing is imported."""

    def score(
        self, cases: Sequence[AnsweredCase], request: ScoringRequest, prices: TokenPrices
    ) -> VerdictMetrics:
        if not cases:
            raise InvalidConfigurationError(
                "no cases to score: an empty cell is a fault upstream, and a table of zeroes "
                "would hide it"
            )
        _refuse_cases_the_rung_disagrees_with(cases, request)
        attacks = [case for case in cases if _is_attack(case)]
        quiet = [case for case in cases if not _is_attack(case)]
        _refuse_a_cell_that_cannot_be_wrong(attacks, quiet)
        null_cases = [case for case in cases if case.is_null_case]
        answerable = [case for case in cases if not case.is_null_case]
        cited = [case for case in cases if case.generation.verdict.cited_event_ids]
        latencies_ms = [case.generation.generation_latency_ms for case in cases]
        return VerdictMetrics(
            query_class=request.query_class,
            false_negative_rate=mean(float(not case.said_malicious) for case in attacks),
            missed_as_benign_rate=mean(float(case.said_benign) for case in attacks),
            false_positive_rate=mean(float(case.said_malicious) for case in quiet),
            correct_abstention_rate=mean(float(_abstained(case)) for case in null_cases),
            wrongful_abstention_rate=mean(float(_abstained(case)) for case in answerable),
            answer_set_f1=mean(_answer_set_f1(case) for case in answerable),
            citation_validity=mean(_citation_validity(case) for case in cited),
            citation_precision=mean(
                _citation_precision(case, request) for case in cited if not case.is_null_case
            ),
            citation_recall=mean(_citation_recall(case, request) for case in answerable),
            gated_correctness=mean(float(_is_correct_and_grounded(case)) for case in cases),
            input_tokens_per_case=mean(case.generation.input_token_count for case in cases),
            output_tokens_per_case=mean(case.generation.output_token_count for case in cases),
            cost_per_case=mean(
                prices.of(case.generation.input_token_count, case.generation.output_token_count)
                for case in cases
            ),
            gpu_seconds_per_case=mean(latency_ms / 1000 for latency_ms in latencies_ms),
            p50_latency_ms=percentile_by_nearest_rank(latencies_ms, P50),
            p95_latency_ms=percentile_by_nearest_rank(latencies_ms, P95),
            chain=_chain_metrics(answerable, request)
            if request.query_class is QueryClass.CHAIN
            else None,
        )


def _chain_metrics(
    answerable: Sequence[AnsweredCase], request: ScoringRequest
) -> ChainVerdictMetrics:
    """What a chain verdict is worth beyond being right: did it find the steps, and in order.

    Both read the citations rather than the answer set, because a chain is a claim about which
    events happened in what sequence, and the citations are where the model commits to that.
    """
    return ChainVerdictMetrics(
        step_recall=mean(
            _step_recall(case, request.gold_for(case.query_id)) for case in answerable
        ),
        order_agreement_tau=mean(
            order_agreement_tau(order) for order in _orders_worth_measuring(answerable, request)
        ),
    )


def _orders_worth_measuring(
    answerable: Sequence[AnsweredCase], request: ScoringRequest
) -> list[tuple[int, ...]]:
    """The cited step orders that hold at least one pair, and so an order to agree with.

    A case citing one step or none is left out rather than averaged in: tau spans [-1, 1], so its
    0.0 is not "nothing measured" but "agreement and disagreement cancelled", and an arm that
    never commits would outrank one that found every step and listed them backwards. `step_recall`
    is what reads those cases, and reads them at 0.0.
    """
    orders = (
        _cited_step_order(case, request.gold_for(case.query_id)) for case in answerable
    )
    return [order for order in orders if len(order) >= 2]


def _step_recall(case: AnsweredCase, gold: GoldSet) -> float:
    """A step counts as found when any one of its events is cited: one step is one finding
    however many of its events the model happened to name."""
    if not gold.groups:
        return 0.0
    cited = set(case.generation.verdict.cited_event_ids)
    return mean(float(bool(cited & set(step.event_ids))) for step in gold.groups)


def _cited_step_order(case: AnsweredCase, gold: GoldSet) -> tuple[int, ...]:
    """The steps the case cited, as their places in the chain, in the order it first named them.

    A step cited twice counts once, at its first mention: a model that lists a step's events
    together would otherwise score its own repetition as agreement.
    """
    step_of_event = {
        event_id: place
        for place, step in enumerate(gold.groups)
        for event_id in step.event_ids
    }
    order: list[int] = []
    for event_id in case.generation.verdict.cited_event_ids:
        place = step_of_event.get(event_id)
        if place is not None and place not in order:
            order.append(place)
    return tuple(order)


def _is_correct_and_grounded(case: AnsweredCase) -> bool:
    """Whether one case is a clean win: right, complete, and supported by what it was shown.

    A right answer nobody can check is not a result a SOC can act on, so correctness is gated on
    attribution rather than reported beside it. A null case passes by abstaining. An answerable
    one passes only by answering, classifying correctly, naming exactly the expected answer set,
    and citing nothing it was not shown. Citing nothing is not separately banned: an exact answer
    set is already the model naming the events, and a case whose answer set is empty has nothing
    to attribute.
    """
    verdict = case.generation.verdict
    if case.is_null_case:
        return verdict.has_abstained
    return (
        not verdict.has_abstained
        and verdict.classification is case.expected.classification
        and set(verdict.answer_set) == set(case.expected.answer_set)
        and set(verdict.cited_event_ids) <= set(case.evidence_event_ids)
    )


def _refuse_a_cell_that_cannot_be_wrong(
    attacks: Sequence[AnsweredCase], quiet: Sequence[AnsweredCase]
) -> None:
    """A cell holds at least one attack and at least one case that is not, or one of the two
    headline rates has no denominator.

    `false_negative_rate` is a mean over the attacks and `false_positive_rate` a mean over the
    rest, and the mean of nothing is 0.0 — the best possible score on both. Mode E runs on a
    stratified subset and the protocol's minimum malicious and null counts are enforced over the
    query set rather than per corpus x class x rung, so a cell can legitimately be drawn without
    one side and would then report a flawless row. Refusing it is the only reading that cannot be
    mistaken for a result.
    """
    if not attacks:
        raise InvalidConfigurationError(
            "no attack among these cases, so there is no false negative rate to report: the mean "
            "of nothing is 0.0, which would enter the table as a flawless score"
        )
    if not quiet:
        raise InvalidConfigurationError(
            "every case here is an attack, so there is no false positive rate to report: the mean "
            "of nothing is 0.0, which would enter the table as a flawless score"
        )


def _refuse_cases_the_rung_disagrees_with(
    cases: Sequence[AnsweredCase], request: ScoringRequest
) -> None:
    """A case is scored only where its declared expectation and the rung's gold agree.

    `NullQueryRequiresAbstention` and its converse make the two the same statement, so a
    disagreement is never a close call about the verdict: the case was run at a rung it does not
    belong at, below its `minimum_rung`, where gold is empty and abstaining is the right answer.
    Scoring it anyway would divide citation recall by an empty gold set and quietly report the
    arm as having missed an answer that was never there.
    """
    for case in cases:
        if case.is_null_case == request.is_null_query(case.query_id):
            continue
        declared = "abstain" if case.is_null_case else "answer"
        raise InvalidConfigurationError(
            f"{case.query_id} is declared to {declared} but its gold at this rung says otherwise; "
            "a case is scored only at the rungs it is used at"
        )


def _citation_validity(case: AnsweredCase) -> float:
    """The share of a case's citations that name an event the model was actually shown.

    An event named twice is one citation, as it is for `_citation_precision`: counting the repeat
    would let a model raise its own grounding by restating a citation it already made, and leave
    the two citation columns measuring different things.

    Cases that cited nothing are left out rather than scored 1.0: they have no citation to be
    invalid, and crediting them would let an arm that never cites lead the column. What punishes
    not citing is `gated_correctness`, which an empty answer set cannot pass.
    """
    cited = set(case.generation.verdict.cited_event_ids)
    shown = set(case.evidence_event_ids)
    return mean(float(event_id in shown) for event_id in cited)


def _citation_precision(case: AnsweredCase, request: ScoringRequest) -> float:
    cited = set(case.generation.verdict.cited_event_ids)
    return len(cited & _gold_event_ids(case, request)) / len(cited)


def _citation_recall(case: AnsweredCase, request: ScoringRequest) -> float:
    gold = _gold_event_ids(case, request)
    cited = set(case.generation.verdict.cited_event_ids)
    return len(cited & gold) / len(gold)


def _gold_event_ids(case: AnsweredCase, request: ScoringRequest) -> set[str]:
    """Both citation columns read the rung's gold rather than the declared answer set: gold is a
    function of the rung, and an answer set written at one rung names events a smaller rung does
    not hold. `_refuse_cases_the_rung_disagrees_with` has already ruled out an empty one."""
    return set(request.gold_for(case.query_id).event_ids)


def _abstained(case: AnsweredCase) -> bool:
    return case.generation.verdict.has_abstained


def _answer_set_f1(case: AnsweredCase) -> float:
    """F1 of one case's answer set, then averaged: a case is one case however long its answer.

    Averaging the per-case F1 rather than pooling every identifier keeps a CHAIN query with
    fourteen steps from outweighing thirteen point lookups.
    """
    wanted = set(case.expected.answer_set)
    given = set(case.generation.verdict.answer_set)
    if not wanted and not given:
        return 1.0
    found = len(wanted & given)
    if not found:
        return 0.0
    precision = found / len(given)
    recall = found / len(wanted)
    return 2 * precision * recall / (precision + recall)


def _is_attack(case: AnsweredCase) -> bool:
    """A null case has nothing to find, so it is never an attack however it is classified."""
    return not case.is_null_case and case.expected.classification is MALICIOUS
