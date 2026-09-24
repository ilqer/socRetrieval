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

**An unreadable reply is a failure of its case, not of the run.** A reply that fails the verdict
schema is read as an abstention that cited nothing (`abstention_for_an_unreadable_reply`) and is
counted in `unreadable_reply_rate`. Wherever an abstention is a failure it fails the same way: a
missed attack, a wrongful abstention, no citation and no step found. Wherever an abstention would
have been right it earns nothing: it is no correct abstention on a null case, not gated-correct,
and its answer set scores 0.0 even where the expected one is empty. A model that failed the schema
on every null query would otherwise lead the correct-abstention column.

Every column that is a mean over cases is computed from each case's own value
(`score_each_case`), which is what the paired tests read, so a per-case value and the mean the
table reports cannot drift apart.

**A case costs every call it made to the served model.** Its tokens and GPU seconds add an agent
loop's calls to the verdict call's (`AnsweredCase.input_token_count`): cost is additive
(ARCHITECTURE 20), and a tie is broken on tokens per case first (protocol
`significance.win_rule`), so the verdict call alone would rank an agent that spent eighty calls as
cheap as an arm that spent none. `cost_per_case` prices them all at the one rate `TokenPrices`
holds, which is right while the loop and the verdict are served by one model, as every plan has
them. The latency percentiles stay the verdict call's, as they are for every arm: no arm's
retrieval time is in them, and an agent's loop is its retrieval.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from bakeoff.domain.agents import NO_MODEL_COST, ModelCost
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.gold import GoldSet
from bakeoff.domain.metrics import (
    CaseOutcome,
    ChainVerdictMetrics,
    ScoringRequest,
    VerdictMetrics,
)
from bakeoff.domain.queries import ExpectedOutcome, QueryClass
from bakeoff.domain.statistics import mean, order_agreement_tau, percentile_by_nearest_rank
from bakeoff.domain.verdicts import (
    GenerationResult,
    TokenPrices,
    Verdict,
    VerdictClassification,
)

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
    is_unreadable_reply: bool = False
    """The reply failed the verdict schema, and `generation` holds the abstention it is read as
    (`abstention_for_an_unreadable_reply`)."""
    agent_loop_cost: ModelCost = NO_MODEL_COST
    """What the served model cost while an agent loop chose the evidence (A5, A6), which
    `generation` does not hold: it is the verdict call's alone. Measured again whenever the loop
    runs again, a resumed run's included, since a resumed run retrieves again."""

    @property
    def query_id(self) -> str:
        """Derived, never stored a second time: the two could then disagree."""
        return self.generation.query_id

    @property
    def input_token_count(self) -> int:
        """Every token the served model read for this case: the agent loop's calls and the
        verdict's. Cost is additive (ARCHITECTURE 20), and counting the verdict call alone would
        rank an agent that spent eighty calls as cheap as one that spent none, which is the first
        thing a tie is broken on (protocol `significance.win_rule`)."""
        return self.generation.input_token_count + self.agent_loop_cost.input_token_count

    @property
    def output_token_count(self) -> int:
        """Every token the served model wrote for this case, the agent loop's and the verdict's."""
        return self.generation.output_token_count + self.agent_loop_cost.output_token_count

    @property
    def gpu_seconds(self) -> float:
        """How long the served model held the card for this case: the wall clock of every call it
        made, the agent loop's and the verdict's, since a local model owns the device for the
        whole of each. Time between calls, running a tool, is not the model's and is left out."""
        return self.generation.generation_latency_ms / 1000 + self.agent_loop_cost.gpu_seconds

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


@dataclass(frozen=True, slots=True)
class GeneratedCase:
    """One case put to the generator and what came back, the moment it came back.

    What a mode-E run keeps when it dies or the generator goes away (`GenerationTrail`), and what a
    later run reuses instead of generating again. It is found again by `reuse_key`: the arm-cell's
    config hash (generator, prompt template, arm, options, corpus and rung) and the digest of the
    exact prompt, so a reply is reused only for the identical prompt under the identical
    configuration. A prompt that changed is a different question and is generated again.
    """

    arm_cell_id: str
    config_hash: str
    prompt_digest: str
    generation: GenerationResult
    is_unreadable_reply: bool
    answered_count: int
    """This one included, counted from the start of the run, reused cases too."""
    planned_count: int
    """Every case the run will answer, so the trail says how far there is still to go."""

    @property
    def query_id(self) -> str:
        return self.generation.query_id

    @property
    def reuse_key(self) -> tuple[str, str, str]:
        return (self.config_hash, self.query_id, self.prompt_digest)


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
        outcomes = score_each_case(cases, request)
        _refuse_a_cell_that_cannot_be_wrong(cases)
        latencies_ms = [case.generation.generation_latency_ms for case in cases]
        return VerdictMetrics(
            query_class=request.query_class,
            false_negative_rate=_mean_where_defined(
                outcome.is_false_negative for outcome in outcomes
            ),
            missed_as_benign_rate=_mean_where_defined(
                outcome.is_missed_as_benign for outcome in outcomes
            ),
            false_positive_rate=_mean_where_defined(
                outcome.is_false_positive for outcome in outcomes
            ),
            correct_abstention_rate=_mean_where_defined(
                outcome.is_correct_abstention for outcome in outcomes
            ),
            wrongful_abstention_rate=_mean_where_defined(
                outcome.is_wrongful_abstention for outcome in outcomes
            ),
            unreadable_reply_rate=_mean_where_defined(
                outcome.is_unreadable_reply for outcome in outcomes
            ),
            answer_set_f1=_mean_where_defined(outcome.answer_set_f1 for outcome in outcomes),
            citation_validity=_mean_where_defined(
                outcome.citation_validity for outcome in outcomes
            ),
            citation_precision=_mean_where_defined(
                outcome.citation_precision for outcome in outcomes
            ),
            citation_recall=_mean_where_defined(outcome.citation_recall for outcome in outcomes),
            gated_correctness=_mean_where_defined(outcome.is_gated_correct for outcome in outcomes),
            input_tokens_per_case=mean(outcome.input_token_count for outcome in outcomes),
            output_tokens_per_case=mean(outcome.output_token_count for outcome in outcomes),
            cost_per_case=mean(
                prices.of(outcome.input_token_count, outcome.output_token_count)
                for outcome in outcomes
            ),
            gpu_seconds_per_case=mean(outcome.gpu_seconds for outcome in outcomes),
            p50_latency_ms=percentile_by_nearest_rank(latencies_ms, P50),
            p95_latency_ms=percentile_by_nearest_rank(latencies_ms, P95),
            chain=_chain_metrics(outcomes) if request.query_class is QueryClass.CHAIN else None,
        )


def score_each_case(
    cases: Sequence[AnsweredCase], request: ScoringRequest
) -> tuple[CaseOutcome, ...]:
    """What each case scored on its own, one value per verdict column that is a mean over cases.

    A column that cannot be true of a case holds None for it (`CaseOutcome`), so a column's mean
    over the values present is what `CaseScorer.score` reports. A case whose gold at this rung
    disagrees with what it was declared to do is refused here too: its citation recall would
    divide by an empty gold set.
    """
    _refuse_cases_the_rung_disagrees_with(cases, request)
    return tuple(_score_case(case, request) for case in cases)


def explain_why_a_cell_cannot_be_wrong(expected: Iterable[ExpectedOutcome]) -> str | None:
    """Why a cell of cases expecting these outcomes cannot be scored, or None when it can.

    A cell holds at least one attack and at least one case that is not, or one of the two headline
    rates has no denominator. `false_negative_rate` is a mean over the attacks and
    `false_positive_rate` a mean over the rest, and the mean of nothing is 0.0 — the best possible
    score on both. Mode E runs on a stratified subset and the protocol's minimum malicious and null
    counts are enforced over the query set rather than per corpus x class x rung, so a cell can
    legitimately be drawn without one side and would then report a flawless row. Decided from what
    the cases expect alone, so the runner asks it before generating anything.
    """
    attack_flags = [is_attack(outcome) for outcome in expected]
    if not any(attack_flags):
        return (
            "no attack among these cases, so there is no false negative rate to report: the mean "
            "of nothing is 0.0, which would enter the table as a flawless score"
        )
    if all(attack_flags):
        return (
            "every case here is an attack, so there is no false positive rate to report: the mean "
            "of nothing is 0.0, which would enter the table as a flawless score"
        )
    return None


def is_attack(expected: ExpectedOutcome) -> bool:
    """A null case has nothing to find, so it is never an attack however it is classified."""
    return not expected.should_abstain and expected.classification is MALICIOUS


def abstention_for_an_unreadable_reply(
    query_id: str,
    refusal: str,
    *,
    input_token_count: int,
    output_token_count: int,
    generation_latency_ms: float,
    provider: str,
    model_version: str,
) -> GenerationResult:
    """What a reply that failed the verdict schema is scored as: an abstention citing nothing.

    The refusal is kept as its rationale, so the case says why. Carried with the tokens and the
    time the failed reply actually cost, which the caller measured.
    """
    return GenerationResult(
        query_id=query_id,
        verdict=Verdict(
            classification=BENIGN,
            confidence=0.0,
            cited_event_ids=(),
            answer_set=(),
            rationale=refusal,
            has_abstained=True,
        ),
        input_token_count=input_token_count,
        output_token_count=output_token_count,
        generation_latency_ms=generation_latency_ms,
        provider=provider,
        model_version=model_version,
    )


def _score_case(case: AnsweredCase, request: ScoringRequest) -> CaseOutcome:
    is_attack_case = is_attack(case.expected)
    is_answerable = not case.is_null_case
    has_cited = bool(case.generation.verdict.cited_event_ids)
    has_abstained = case.generation.verdict.has_abstained
    has_declined_readably = has_abstained and not case.is_unreadable_reply
    is_chain = request.query_class is QueryClass.CHAIN
    gold = request.gold_for(case.query_id)
    step_order = _cited_step_order(case, gold) if is_chain and is_answerable else ()
    precision = _citation_precision(case, request) if has_cited and is_answerable else None
    return CaseOutcome(
        query_id=case.query_id,
        is_false_negative=not case.said_malicious if is_attack_case else None,
        is_missed_as_benign=case.said_benign if is_attack_case else None,
        is_false_positive=None if is_attack_case else case.said_malicious,
        has_abstained=has_abstained,
        is_correct_abstention=None if is_answerable else has_declined_readably,
        is_wrongful_abstention=has_abstained if is_answerable else None,
        is_unreadable_reply=case.is_unreadable_reply,
        answer_set_f1=_answer_set_f1(case) if is_answerable else None,
        citation_validity=_citation_validity(case) if has_cited else None,
        citation_precision=precision,
        citation_recall=_citation_recall(case, request) if is_answerable else None,
        is_gated_correct=_is_correct_and_grounded(case),
        input_token_count=case.input_token_count,
        output_token_count=case.output_token_count,
        gpu_seconds=case.gpu_seconds,
        step_recall=_step_recall(case, gold) if is_chain and is_answerable else None,
        order_agreement_tau=_order_agreement(step_order),
        malicious_probability=case.generation.malicious_probability,
    )


def _mean_where_defined(values: Iterable[float | bool | None]) -> float:
    """The mean over the cases a column can be true of; None marks every other case."""
    return mean(float(value) for value in values if value is not None)


def _chain_metrics(outcomes: Sequence[CaseOutcome]) -> ChainVerdictMetrics:
    """What a chain verdict is worth beyond being right: did it find the steps, and in order.

    Both read the citations rather than the answer set, because a chain is a claim about which
    events happened in what sequence, and the citations are where the model commits to that.
    """
    return ChainVerdictMetrics(
        step_recall=_mean_where_defined(outcome.step_recall for outcome in outcomes),
        order_agreement_tau=_mean_where_defined(
            outcome.order_agreement_tau for outcome in outcomes
        ),
    )


def _order_agreement(step_order: tuple[int, ...]) -> float | None:
    """Tau of the cited step order, or None when it holds no pair and so no order to agree with.

    A case citing one step or none is left out rather than averaged in: tau spans [-1, 1], so its
    0.0 is not "nothing measured" but "agreement and disagreement cancelled", and an arm that
    never commits would outrank one that found every step and listed them backwards. `step_recall`
    is what reads those cases, and reads them at 0.0.
    """
    return order_agreement_tau(step_order) if len(step_order) >= 2 else None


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
        event_id: place for place, step in enumerate(gold.groups) for event_id in step.event_ids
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
    to attribute. An unreadable reply never passes: nobody could read what it answered.
    """
    if case.is_unreadable_reply:
        return False
    verdict = case.generation.verdict
    if case.is_null_case:
        return verdict.has_abstained
    return (
        not verdict.has_abstained
        and verdict.classification is case.expected.classification
        and set(verdict.answer_set) == set(case.expected.answer_set)
        and set(verdict.cited_event_ids) <= set(case.evidence_event_ids)
    )


def _refuse_a_cell_that_cannot_be_wrong(cases: Sequence[AnsweredCase]) -> None:
    """Refusing it is the only reading that cannot be mistaken for a result
    (`explain_why_a_cell_cannot_be_wrong`)."""
    reason = explain_why_a_cell_cannot_be_wrong(case.expected for case in cases)
    if reason is not None:
        raise InvalidConfigurationError(reason)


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


def _answer_set_f1(case: AnsweredCase) -> float:
    """F1 of one case's answer set, then averaged: a case is one case however long its answer.

    Averaging the per-case F1 rather than pooling every identifier keeps a CHAIN query with
    fourteen steps from outweighing thirteen point lookups. An unreadable reply named nothing
    anybody could read, so it scores 0.0 even where the expected answer set is empty.
    """
    if case.is_unreadable_reply:
        return 0.0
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
