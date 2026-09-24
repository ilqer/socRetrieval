"""Mode R, from the ranked list. Every expected value here is computed by hand.

A silent bug in any of these invalidates every table in the final report, so the fixtures are
small enough to check on paper and the arithmetic is written out in the comments.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from bakeoff.domain.gold import GoldGroup, GoldSet
from bakeoff.domain.metrics import (
    ChainRetrievalMetrics,
    PointLookupRetrievalMetrics,
    PrecedentRetrievalMetrics,
    ScoringRequest,
)
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.result_rows import retrieval_metric_columns
from bakeoff.domain.retrieval import IndexStatistics, RetrievalResult, RetrievedEvidence
from bakeoff.domain.retrieval_scoring import RankedListScorer

STATISTICS = IndexStatistics(document_count=6, build_seconds=0.25, size_bytes=4096)


def result_of(
    query_id: str, ranked: Sequence[tuple[str, float]], latency_ms: float = 1.0
) -> RetrievalResult:
    return RetrievalResult(
        query_id=query_id,
        arm_id="a1_bm25",
        evidence=tuple(
            RetrievedEvidence(event_id=event_id, rendered_text="", score=score, rank=rank)
            for rank, (event_id, score) in enumerate(ranked, start=1)
        ),
        retrieval_latency_ms=latency_ms,
        config_hash="test",
    )


def request_for(
    protocol: ProtocolConstants, query_class: QueryClass, gold: dict[str, GoldSet]
) -> ScoringRequest:
    return ScoringRequest.from_protocol(protocol, query_class, gold, STATISTICS)


def test_recall_counts_the_gold_events_found_by_each_depth(protocol: ProtocolConstants) -> None:
    # q1 gold {e2, e5}: nothing by rank 1, both by rank 5  -> 0/2 then 2/2
    # q2 gold {e9}:     found at rank 1                    -> 1/1 then 1/1
    results = [
        result_of("q1", [("e1", 9.0), ("e2", 8.0), ("e3", 7.0), ("e4", 6.0), ("e5", 5.0)]),
        result_of("q2", [("e9", 9.0), ("e1", 8.0)]),
    ]
    gold = {"q1": GoldSet(("e2", "e5")), "q2": GoldSet(("e9",))}

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert metrics.recall_at_k[1] == pytest.approx(0.5)
    assert metrics.recall_at_k[5] == pytest.approx(1.0)


def test_point_lookup_reports_hit_rate_and_reciprocal_rank(protocol: ProtocolConstants) -> None:
    # q1: first gold at rank 2 -> hit@1 0, hit@5 1, 1/2
    # q2: first gold at rank 1 -> hit@1 1, hit@5 1, 1/1
    results = [
        result_of("q1", [("e1", 9.0), ("e2", 8.0), ("e3", 7.0), ("e4", 6.0), ("e5", 5.0)]),
        result_of("q2", [("e9", 9.0), ("e1", 8.0)]),
    ]
    gold = {"q1": GoldSet(("e2", "e5")), "q2": GoldSet(("e9",))}

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert isinstance(metrics.per_class, PointLookupRetrievalMetrics)
    assert metrics.per_class.hit_at_k[1] == pytest.approx(0.5)
    assert metrics.per_class.hit_at_k[5] == pytest.approx(1.0)
    assert metrics.per_class.mrr == pytest.approx(0.75)


def test_a_query_that_finds_nothing_contributes_a_zero_reciprocal_rank(
    protocol: ProtocolConstants,
) -> None:
    results = [result_of("q1", [("e1", 9.0)]), result_of("q2", [("e9", 9.0)])]
    gold = {"q1": GoldSet(("e7",)), "q2": GoldSet(("e9",))}

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert isinstance(metrics.per_class, PointLookupRetrievalMetrics)
    assert metrics.per_class.mrr == pytest.approx(0.5)


def test_precedent_reports_gain_discounted_by_rank(protocol: ProtocolConstants) -> None:
    # q1 gold {e1} at rank 1: DCG 1/log2(2) = 1.0,           IDCG 1.0  -> 1.0
    # q2 gold {e2} at rank 2: DCG 1/log2(3) = 0.6309297536,  IDCG 1.0  -> 0.6309297536
    # mean = 0.8154648768
    results = [
        result_of("q1", [("e1", 9.0), ("e2", 8.0)]),
        result_of("q2", [("e1", 9.0), ("e2", 8.0)]),
    ]
    gold = {
        "q1": GoldSet(("e1",), (GoldGroup("r2/T1110", ("e1",)),)),
        "q2": GoldSet(("e2",), (GoldGroup("r3/T1110", ("e2",)),)),
    }

    metrics = RankedListScorer().score(results, request_for(protocol, QueryClass.PRECEDENT, gold))

    assert isinstance(metrics.per_class, PrecedentRetrievalMetrics)
    assert metrics.per_class.ndcg_at_10 == pytest.approx(0.8154648768, abs=1e-9)


def test_an_incident_counts_once_however_many_of_its_events_are_found(
    protocol: ProtocolConstants,
) -> None:
    """A group is found when any one member is: two events of one incident are one finding."""
    results = [result_of("q1", [("e2", 9.0), ("e3", 8.0), ("e4", 7.0)])]
    gold = {
        "q1": GoldSet(
            ("e2", "e3", "e7"),
            (GoldGroup("r2/T1110", ("e2", "e3")), GoldGroup("r3/T1078", ("e7",))),
        )
    }

    metrics = RankedListScorer().score(results, request_for(protocol, QueryClass.PRECEDENT, gold))

    assert isinstance(metrics.per_class, PrecedentRetrievalMetrics)
    assert metrics.per_class.incident_recall_at_10 == pytest.approx(0.5)


def test_chain_reports_steps_found_and_whether_the_whole_chain_was(
    protocol: ProtocolConstants,
) -> None:
    # three steps, two of them reached by rank 5 -> 2/3 of steps, and not the whole chain
    results = [result_of("q1", [("e1", 9.0), ("e2", 8.0), ("e3", 7.0), ("e4", 6.0), ("e5", 5.0)])]
    gold = {
        "q1": GoldSet(
            ("e1", "e2", "e9"),
            (
                GoldGroup("T1078", ("e1",)),
                GoldGroup("T1110", ("e2",)),
                GoldGroup("T1021", ("e9",)),
            ),
        )
    }

    metrics = RankedListScorer().score(results, request_for(protocol, QueryClass.CHAIN, gold))

    assert isinstance(metrics.per_class, ChainRetrievalMetrics)
    assert metrics.per_class.step_recall_at_k[5] == pytest.approx(2 / 3)
    assert metrics.per_class.all_steps_found_at_k[5] == pytest.approx(0.0)
    assert metrics.per_class.all_steps_found_at_k[10] == pytest.approx(0.0)


def test_a_chain_whose_every_step_is_found_scores_one(protocol: ProtocolConstants) -> None:
    results = [result_of("q1", [("e1", 9.0), ("e2", 8.0)])]
    gold = {"q1": GoldSet(("e1", "e2"), (GoldGroup("T1078", ("e1",)), GoldGroup("T1110", ("e2",))))}

    metrics = RankedListScorer().score(results, request_for(protocol, QueryClass.CHAIN, gold))

    assert isinstance(metrics.per_class, ChainRetrievalMetrics)
    assert metrics.per_class.step_recall_at_k[5] == pytest.approx(1.0)
    assert metrics.per_class.all_steps_found_at_k[5] == pytest.approx(1.0)


def test_a_null_query_is_left_out_of_recall_rather_than_scored_zero(
    protocol: ProtocolConstants,
) -> None:
    """Its gold set is empty, so it has nothing to recall; counting it as a miss would punish an
    arm for the query having no answer."""
    results = [result_of("q1", [("e1", 9.0)]), result_of("null", [("e5", 2.0)])]
    gold = {"q1": GoldSet(("e1",)), "null": GoldSet(())}

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert metrics.recall_at_k[1] == pytest.approx(1.0)


def test_the_null_margin_is_how_far_null_queries_score_below_answerable_ones(
    protocol: ProtocolConstants,
) -> None:
    """The abstention threshold is calibrated on this; a margin at or below zero means no
    threshold on this arm's scores can separate the two."""
    results = [result_of("q1", [("e1", 8.0)]), result_of("null", [("e5", 2.0)])]
    gold = {"q1": GoldSet(("e1",)), "null": GoldSet(())}

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert metrics.null_score_margin == pytest.approx(6.0)


def test_with_no_null_queries_there_is_no_margin_to_report(protocol: ProtocolConstants) -> None:
    results = [result_of("q1", [("e1", 8.0)])]

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, {"q1": GoldSet(("e1",))})
    )

    assert metrics.null_score_margin == pytest.approx(0.0)


def test_latency_is_reported_by_nearest_rank_so_no_value_is_invented(
    protocol: ProtocolConstants,
) -> None:
    # four measurements: p50 is the 2nd (ceil(0.5*4)), p95 the 4th (ceil(0.95*4))
    results = [
        result_of(f"q{index}", [("e1", 1.0)], latency_ms=float(index)) for index in (1, 2, 3, 4)
    ]
    gold = {f"q{index}": GoldSet(("e1",)) for index in (1, 2, 3, 4)}

    metrics = RankedListScorer().score(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert metrics.p50_latency_ms == pytest.approx(2.0)
    assert metrics.p95_latency_ms == pytest.approx(4.0)


def test_the_index_it_was_measured_on_is_carried_through(protocol: ProtocolConstants) -> None:
    metrics = RankedListScorer().score(
        [result_of("q1", [("e1", 1.0)])],
        request_for(protocol, QueryClass.POINT_LOOKUP, {"q1": GoldSet(("e1",))}),
    )

    assert metrics.index_build_seconds == pytest.approx(0.25)
    assert metrics.index_size_bytes == 4096


def test_scoring_no_results_at_all_is_refused(protocol: ProtocolConstants) -> None:
    """An empty cell is a bug upstream, and a table of zeroes would hide it."""
    with pytest.raises(Exception, match="no results"):
        RankedListScorer().score([], request_for(protocol, QueryClass.POINT_LOOKUP, {}))


def test_the_depths_come_from_the_protocol(protocol: ProtocolConstants) -> None:
    request = request_for(protocol, QueryClass.POINT_LOOKUP, {"q1": GoldSet(("e1",))})

    assert request.recall_depths == protocol.require_integers("metrics.recall_at_k")
    assert request.hit_depths == protocol.require_integers("metrics.hit_at_k")
    assert request.precedent_depth == protocol.require_integers("metrics.ndcg_at_k")[0]


# ---- per query: what the paired tests read ------------------------------------------------------


def test_each_answerable_query_carries_its_own_value_of_every_metric(
    protocol: ProtocolConstants,
) -> None:
    # q1: first gold at rank 2 -> mrr 1/2, hit@1 0, hit@5 1, recall@5 2/2
    # q2: first gold at rank 1 -> mrr 1/1, hit@1 1, hit@5 1, recall@5 1/1
    results = [
        result_of("q1", [("e1", 9.0), ("e2", 8.0), ("e3", 7.0), ("e4", 6.0), ("e5", 5.0)]),
        result_of("q2", [("e9", 9.0), ("e1", 8.0)]),
    ]
    gold = {"q1": GoldSet(("e2", "e5")), "q2": GoldSet(("e9",))}

    outcomes = RankedListScorer().score_each_query(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    by_query_id = {outcome.query_id: outcome.value_by_metric_name for outcome in outcomes}
    assert by_query_id["q1"]["mrr"] == pytest.approx(0.5)
    assert by_query_id["q1"]["hit_at_1"] == 0.0
    assert by_query_id["q1"]["hit_at_5"] == 1.0
    assert by_query_id["q1"]["recall_at_5"] == pytest.approx(1.0)
    assert by_query_id["q2"]["mrr"] == pytest.approx(1.0)


def test_a_null_query_has_no_outcome_as_it_has_no_place_in_any_mean(
    protocol: ProtocolConstants,
) -> None:
    results = [result_of("q1", [("e1", 9.0)]), result_of("null", [("e5", 2.0)])]
    gold = {"q1": GoldSet(("e1",)), "null": GoldSet(())}

    outcomes = RankedListScorer().score_each_query(
        results, request_for(protocol, QueryClass.POINT_LOOKUP, gold)
    )

    assert [outcome.query_id for outcome in outcomes] == ["q1"]


@pytest.mark.parametrize("query_class", list(QueryClass))
def test_the_mean_of_each_query_column_is_the_results_table_value(
    protocol: ProtocolConstants, query_class: QueryClass
) -> None:
    """The per-query table and the results table name one metric one way. If they drifted, the
    paired test would read a different metric from the one the table reports."""
    results = [
        result_of("q1", [("e1", 9.0), ("e2", 8.0), ("e3", 7.0)]),
        result_of("q2", [("e4", 9.0), ("e9", 8.0)]),
        result_of("null", [("e5", 2.0)]),
    ]
    gold = {
        "q1": GoldSet(("e2", "e3"), (GoldGroup("s1", ("e2",)), GoldGroup("s2", ("e3",)))),
        "q2": GoldSet(("e9", "e7"), (GoldGroup("s1", ("e9",)), GoldGroup("s2", ("e7",)))),
        "null": GoldSet(()),
    }
    request = request_for(protocol, query_class, gold)
    scorer = RankedListScorer()

    table_values = retrieval_metric_columns(scorer.score(results, request))
    outcomes = scorer.score_each_query(results, request)

    assert set(outcomes[0].value_by_metric_name) == set(table_values)
    for metric_name, table_value in table_values.items():
        per_query = [outcome.value_by_metric_name[metric_name] for outcome in outcomes]
        assert sum(per_query) / len(per_query) == pytest.approx(table_value), metric_name
