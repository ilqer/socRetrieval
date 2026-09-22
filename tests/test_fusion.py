"""How two ranked lists become one (protocol `fusion.*`). Every value here is computed by hand."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.fusion import FusionMethod, FusionOptions, fuse
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.retrieval import ScoredDocument


def listed(*pairs: tuple[str, float]) -> tuple[ScoredDocument, ...]:
    return tuple(
        ScoredDocument(document_id=document_id, score=score) for document_id, score in pairs
    )


def ranked(fused: Sequence[ScoredDocument]) -> list[str]:
    return [hit.document_id for hit in fused]


def test_reciprocal_rank_fusion_rewards_a_document_both_lists_found(
    protocol: ProtocolConstants,
) -> None:
    # k = 60. d1 is lexical rank 1 -> 1/61. d3 is dense rank 2 -> 1/62.
    # d2 is lexical rank 2 and dense rank 1 -> 1/62 + 1/61, which beats either alone.
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.RECIPROCAL_RANK)
    fused = fuse(listed(("d1", 10.0), ("d2", 5.0)), listed(("d2", 0.9), ("d3", 0.1)), options)

    assert ranked(fused) == ["d2", "d1", "d3"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_reciprocal_rank_fusion_reads_ranks_and_never_scores(
    protocol: ProtocolConstants,
) -> None:
    """BM25 scores and cosines are not on one scale, which is the reason RRF is the default."""
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.RECIPROCAL_RANK)

    modest = fuse(listed(("d1", 1.0), ("d2", 0.9)), listed(("d2", 0.5)), options)
    enormous = fuse(listed(("d1", 9000.0), ("d2", 8000.0)), listed(("d2", 0.5)), options)

    assert [hit.score for hit in modest] == [
        pytest.approx(hit.score) for hit in enormous
    ]


def test_a_smaller_k_widens_the_gap_between_ranks(protocol: ProtocolConstants) -> None:
    options = FusionOptions.from_protocol(
        protocol, method=FusionMethod.RECIPROCAL_RANK, rrf_k=10
    )
    fused = fuse(listed(("d1", 10.0), ("d2", 5.0)), (), options)

    assert fused[0].score == pytest.approx(1 / 11)
    assert fused[1].score == pytest.approx(1 / 12)


def test_convex_combination_normalises_each_list_before_weighing_it(
    protocol: ProtocolConstants,
) -> None:
    # lexical 10/6/2 -> 1.0/0.5/0.0   dense 0.8/0.4/0.0 -> 1.0/0.5/0.0
    # at a dense weight of 0.75: d3 = 0.75, d2 = 0.375 + 0.125, d1 = 0.25
    options = FusionOptions.from_protocol(
        protocol, method=FusionMethod.CONVEX, dense_weight=0.75
    )
    fused = fuse(
        listed(("d1", 10.0), ("d2", 6.0), ("d3", 2.0)),
        listed(("d3", 0.8), ("d2", 0.4), ("d1", 0.0)),
        options,
    )

    assert ranked(fused) == ["d3", "d2", "d1"]
    assert fused[0].score == pytest.approx(0.75)
    assert fused[1].score == pytest.approx(0.5)
    assert fused[2].score == pytest.approx(0.25)


def test_a_dense_weight_of_one_is_the_dense_leg_alone(protocol: ProtocolConstants) -> None:
    """0.0 and 1.0 are the pure lexical and pure dense legs (protocol §3 r25)."""
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.CONVEX, dense_weight=1.0)
    fused = fuse(listed(("d1", 10.0), ("d2", 6.0)), listed(("d2", 0.8), ("d1", 0.4)), options)

    assert ranked(fused) == ["d2", "d1"]


def test_a_dense_weight_of_zero_is_the_lexical_leg_alone(protocol: ProtocolConstants) -> None:
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.CONVEX, dense_weight=0.0)
    fused = fuse(listed(("d1", 10.0), ("d2", 6.0)), listed(("d2", 0.8), ("d1", 0.4)), options)

    assert ranked(fused) == ["d1", "d2"]


def test_a_list_whose_scores_are_all_equal_normalises_to_the_top(
    protocol: ProtocolConstants,
) -> None:
    """Min-max has no range to divide by. They are all the best the list found, so they all are."""
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.CONVEX, dense_weight=1.0)
    fused = fuse((), listed(("d1", 0.5), ("d2", 0.5)), options)

    assert [hit.score for hit in fused] == [pytest.approx(1.0), pytest.approx(1.0)]


def test_a_document_only_one_list_found_keeps_that_list_s_contribution(
    protocol: ProtocolConstants,
) -> None:
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.CONVEX, dense_weight=0.5)
    fused = fuse(listed(("d1", 10.0), ("d2", 6.0)), listed(("d3", 0.8), ("d4", 0.2)), options)

    assert set(ranked(fused)) == {"d1", "d2", "d3", "d4"}


def test_ties_break_by_identifier_so_a_ranking_never_depends_on_insertion_order(
    protocol: ProtocolConstants,
) -> None:
    options = FusionOptions.from_protocol(protocol, method=FusionMethod.RECIPROCAL_RANK)
    fused = fuse(listed(("zz", 1.0)), listed(("aa", 1.0)), options)

    assert ranked(fused) == ["aa", "zz"]


def test_a_weight_outside_the_unit_interval_is_not_a_convex_combination(
    protocol: ProtocolConstants,
) -> None:
    with pytest.raises(InvalidConfigurationError, match="outside"):
        FusionOptions.from_protocol(protocol, method=FusionMethod.CONVEX, dense_weight=1.5)


def test_the_protocol_supplies_what_the_sweep_does_not(protocol: ProtocolConstants) -> None:
    options = FusionOptions.from_protocol(protocol)

    assert options.method is FusionMethod.RECIPROCAL_RANK
    assert options.rrf_k == 60
    assert options.dense_weight == pytest.approx(0.5)
