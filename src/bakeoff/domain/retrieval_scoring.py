"""Mode R: what a ranked list is worth, per query class, with no generator involved.

These computations are the research result. Every one of them is pure, is tested against values
worked out by hand, and reports per class rather than pooled (protocol §4.8), because a single
average hides that one arm dominates a class and fails another.

Queries whose gold set is empty are left out of every recall-shaped metric: they have nothing to
recall, and counting them as misses would score an arm on the query having no answer. What they
do measure is `null_score_margin`, which is what an abstention threshold is calibrated on.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.gold import GoldSet
from bakeoff.domain.metrics import (
    ChainRetrievalMetrics,
    ClassRetrievalMetrics,
    PointLookupRetrievalMetrics,
    PrecedentRetrievalMetrics,
    QueryOutcome,
    RetrievalMetrics,
    ScoringRequest,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.retrieval import RetrievalResult
from bakeoff.domain.statistics import mean, percentile_by_nearest_rank

P50 = 0.50
P95 = 0.95


class RankedListScorer:
    """The mode-R scorer. Fills `RetrievalScorer`; it is a Protocol, so nothing is imported."""

    def score(
        self, results: Sequence[RetrievalResult], request: ScoringRequest
    ) -> RetrievalMetrics:
        if not results:
            raise InvalidConfigurationError(
                "no results to score: an empty cell is a fault upstream, and a table of zeroes "
                "would hide it"
            )
        answerable = [
            (result, request.gold_for(result.query_id))
            for result in results
            if not request.is_null_query(result.query_id)
        ]
        latencies_ms = [result.retrieval_latency_ms for result in results]
        return RetrievalMetrics(
            query_class=request.query_class,
            recall_at_k={
                depth: mean(_recall(result, gold, depth) for result, gold in answerable)
                for depth in request.recall_depths
            },
            per_class=_per_class_metrics(answerable, request),
            null_score_margin=_null_score_margin(results, request),
            p50_latency_ms=percentile_by_nearest_rank(latencies_ms, P50),
            p95_latency_ms=percentile_by_nearest_rank(latencies_ms, P95),
            index_build_seconds=request.index_statistics.build_seconds,
            index_size_bytes=request.index_statistics.size_bytes,
        )

    def score_each_query(
        self, results: Sequence[RetrievalResult], request: ScoringRequest
    ) -> tuple[QueryOutcome, ...]:
        """What each answerable query scored on its own, one value per metric the class reports.

        Null queries have no outcome, as they have no place in any mean (module docstring), so a
        column's mean over these outcomes is the value `score` reports for it.
        """
        return tuple(
            QueryOutcome(
                query_id=result.query_id,
                value_by_metric_name=_values_of_one_query(
                    result, request.gold_for(result.query_id), request
                ),
            )
            for result in results
            if not request.is_null_query(result.query_id)
        )


type ScoredQueries = Sequence[tuple[RetrievalResult, GoldSet]]


def _per_class_metrics(answerable: ScoredQueries, request: ScoringRequest) -> ClassRetrievalMetrics:
    if request.query_class is QueryClass.POINT_LOOKUP:
        return PointLookupRetrievalMetrics(
            hit_at_k={
                depth: mean(_hit(result, gold, depth) for result, gold in answerable)
                for depth in request.hit_depths
            },
            mrr=mean(_reciprocal_rank(result, gold) for result, gold in answerable),
        )
    if request.query_class is QueryClass.PRECEDENT:
        depth = request.precedent_depth
        return PrecedentRetrievalMetrics(
            ndcg_at_10=mean(_ndcg(result, gold, depth) for result, gold in answerable),
            incident_recall_at_10=mean(
                _group_recall(result, gold, depth) for result, gold in answerable
            ),
        )
    return ChainRetrievalMetrics(
        step_recall_at_k={
            depth: mean(_group_recall(result, gold, depth) for result, gold in answerable)
            for depth in request.recall_depths
        },
        all_steps_found_at_k={
            depth: mean(
                float(_group_recall(result, gold, depth) == 1.0) for result, gold in answerable
            )
            for depth in request.recall_depths
        },
    )


def _values_of_one_query(
    result: RetrievalResult, gold: GoldSet, request: ScoringRequest
) -> dict[str, float]:
    """Named as `result_rows` names the means; a test holds the two spellings together."""
    values = {f"recall_at_{depth}": _recall(result, gold, depth) for depth in request.recall_depths}
    if request.query_class is QueryClass.POINT_LOOKUP:
        values |= {f"hit_at_{depth}": _hit(result, gold, depth) for depth in request.hit_depths}
        values["mrr"] = _reciprocal_rank(result, gold)
    elif request.query_class is QueryClass.PRECEDENT:
        values["ndcg_at_10"] = _ndcg(result, gold, request.precedent_depth)
        values["incident_recall_at_10"] = _group_recall(result, gold, request.precedent_depth)
    else:
        for depth in request.recall_depths:
            step_recall = _group_recall(result, gold, depth)
            values[f"step_recall_at_{depth}"] = step_recall
            values[f"all_steps_found_at_{depth}"] = float(step_recall == 1.0)
    return values


def _recall(result: RetrievalResult, gold: GoldSet, depth: int) -> float:
    found = set(result.ranked_event_ids[:depth]) & set(gold.event_ids)
    return len(found) / len(set(gold.event_ids))


def _hit(result: RetrievalResult, gold: GoldSet, depth: int) -> float:
    return float(bool(set(result.ranked_event_ids[:depth]) & set(gold.event_ids)))


def _reciprocal_rank(result: RetrievalResult, gold: GoldSet) -> float:
    """Zero when nothing was found, so a query with no hit lowers the mean rather than skipping."""
    wanted = set(gold.event_ids)
    for rank, event_id in enumerate(result.ranked_event_ids, start=1):
        if event_id in wanted:
            return 1.0 / rank
    return 0.0


def _ndcg(result: RetrievalResult, gold: GoldSet, depth: int) -> float:
    """Binary relevance (protocol §4.5): an event is gold or it is not, with no graded judgement."""
    wanted = set(gold.event_ids)
    gain = sum(
        _discount(rank)
        for rank, event_id in enumerate(result.ranked_event_ids[:depth], start=1)
        if event_id in wanted
    )
    ideal = sum(_discount(rank) for rank in range(1, min(depth, len(wanted)) + 1))
    return gain / ideal if ideal else 0.0


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def _group_recall(result: RetrievalResult, gold: GoldSet, depth: int) -> float:
    """A group counts as found when any one member is: one incident, or one chain step, is one
    finding however many of its events the list happens to hold."""
    if not gold.groups:
        return 0.0
    retrieved = set(result.ranked_event_ids[:depth])
    found = sum(bool(retrieved & set(group.event_ids)) for group in gold.groups)
    return found / len(gold.groups)


def _null_score_margin(results: Sequence[RetrievalResult], request: ScoringRequest) -> float:
    """How far the top score on null queries sits below the top score on answerable ones.

    `generator.abstention_threshold` is calibrated on this. Scores are comparable only inside one
    arm and cell, which is the only place this number is ever read. A margin at or below zero says
    no threshold on this arm's scores can tell a null query from an answerable one.
    """
    null_tops = [_top_score(result) for result in results if request.is_null_query(result.query_id)]
    answerable_tops = [
        _top_score(result) for result in results if not request.is_null_query(result.query_id)
    ]
    if not null_tops or not answerable_tops:
        return 0.0
    return mean(answerable_tops) - mean(null_tops)


def _top_score(result: RetrievalResult) -> float:
    return result.evidence[0].score if result.evidence else 0.0
