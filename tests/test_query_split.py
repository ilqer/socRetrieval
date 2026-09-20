"""The tuning and reporting split is drawn once, by seed cluster, per class and corpus.

Hand arithmetic for the share: 30% of 10 clusters is 3, of 5 is 1.5 rounded half up to 2, of 2 is
0.6 rounded to 1, and of 1 is 0.3 rounded to 0.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from bakeoff.domain.errors import InvalidConfigurationError, SelectionSplitViolationError
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import (
    QuerySplit,
    SplitRole,
    draw_query_split,
    find_straddling_clusters,
    require_selection_on_tuning_split,
)
from query_builders import make_query

SEED = 20260918
SHARE = 0.30


def seeds(
    prefix: str, count: int, query_class: QueryClass, corpus_id: str = "fixture"
) -> list[EvaluationQuery]:
    return [
        make_query(f"{prefix}-{index:03d}", query_class, corpus_id=corpus_id)
        for index in range(count)
    ]


def paraphrases(of: EvaluationQuery, count: int) -> list[EvaluationQuery]:
    return [
        make_query(f"{of.query_id}-p{index}", of.query_class, paraphrase_of=of.query_id)
        for index in range(count)
    ]


@pytest.mark.parametrize(("clusters", "tuning"), [(10, 3), (5, 2), (2, 1), (1, 0)])
def test_the_tuning_share_is_the_protocol_share_of_clusters_rounded_half_up(
    clusters: int, tuning: int
) -> None:
    queries = seeds("PL", clusters, QueryClass.POINT_LOOKUP)

    split = draw_query_split(queries, SEED, SHARE)

    assert Counter(split.role_of(query) for query in queries)[SplitRole.TUNING] == tuning


def test_a_paraphrase_always_lands_on_the_same_side_as_its_seed() -> None:
    seed_queries = seeds("PL", 20, QueryClass.POINT_LOOKUP)
    every_query = seed_queries + [p for seed in seed_queries for p in paraphrases(seed, 3)]

    split = draw_query_split(every_query, SEED, SHARE)

    for seed in seed_queries:
        for paraphrase in paraphrases(seed, 3):
            assert split.role_of(paraphrase) is split.role_of(seed)
    assert find_straddling_clusters(every_query, split) == ()


def test_the_share_counts_clusters_not_queries() -> None:
    """Twenty paraphrases of one seed are one cluster: 10 clusters still give 3 tuning."""
    seed_queries = seeds("PL", 10, QueryClass.POINT_LOOKUP)
    every_query = seed_queries + paraphrases(seed_queries[0], 20)

    split = draw_query_split(every_query, SEED, SHARE)

    tuning_clusters = {
        query.cluster_id for query in every_query if split.role_of(query) is SplitRole.TUNING
    }
    assert len(tuning_clusters) == 3


def test_the_same_seed_gives_the_identical_split() -> None:
    queries = seeds("PL", 40, QueryClass.POINT_LOOKUP)

    assert draw_query_split(queries, SEED, SHARE) == draw_query_split(queries, SEED, SHARE)


def test_the_order_the_queries_arrive_in_does_not_change_the_split() -> None:
    queries = seeds("PL", 40, QueryClass.POINT_LOOKUP) + seeds("CH", 40, QueryClass.CHAIN)
    shuffled = list(queries)
    random.Random(7).shuffle(shuffled)

    assert draw_query_split(queries, SEED, SHARE) == draw_query_split(shuffled, SEED, SHARE)


def test_a_different_seed_draws_a_different_split() -> None:
    queries = seeds("PL", 40, QueryClass.POINT_LOOKUP)

    assert draw_query_split(queries, SEED, SHARE) != draw_query_split(queries, SEED + 1, SHARE)


def test_each_class_and_corpus_is_split_on_its_own_and_unaffected_by_the_others() -> None:
    lookups = seeds("PL", 40, QueryClass.POINT_LOOKUP)
    alone = draw_query_split(lookups, SEED, SHARE)

    crowded = draw_query_split(
        lookups
        + seeds("CH", 40, QueryClass.CHAIN)
        + seeds("XL", 40, QueryClass.POINT_LOOKUP, corpus_id="other"),
        SEED,
        SHARE,
    )

    for query in lookups:
        assert crowded.role_of(query) is alone.role_of(query)


def test_every_class_and_corpus_gets_its_own_thirty_percent() -> None:
    queries = (
        seeds("PL", 10, QueryClass.POINT_LOOKUP)
        + seeds("CH", 20, QueryClass.CHAIN)
        + seeds("XL", 10, QueryClass.POINT_LOOKUP, corpus_id="other")
    )

    split = draw_query_split(queries, SEED, SHARE)

    def tuning_count(prefix: str) -> int:
        return sum(
            split.role_of(query) is SplitRole.TUNING
            for query in queries
            if query.query_id.startswith(prefix)
        )

    assert (tuning_count("PL"), tuning_count("CH"), tuning_count("XL")) == (3, 6, 3)


def test_a_paraphrase_of_a_seed_in_another_class_cannot_be_split_consistently() -> None:
    seed_query = make_query("PL-1", QueryClass.POINT_LOOKUP)
    stray = make_query("CH-1", QueryClass.CHAIN, paraphrase_of="PL-1")

    with pytest.raises(InvalidConfigurationError, match="PL-1"):
        draw_query_split([seed_query, stray], SEED, SHARE)


def test_repeated_query_identifiers_are_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="PL-1"):
        draw_query_split([make_query("PL-1"), make_query("PL-1")], SEED, SHARE)


def test_an_unknown_query_has_no_role() -> None:
    split = draw_query_split(seeds("PL", 4, QueryClass.POINT_LOOKUP), SEED, SHARE)

    with pytest.raises(InvalidConfigurationError, match="PL-ghost"):
        split.role_of(make_query("PL-ghost"))


def test_a_cluster_whose_members_sit_on_both_sides_is_reported() -> None:
    seed_queries = seeds("PL", 20, QueryClass.POINT_LOOKUP)
    every_query = seed_queries + paraphrases(seed_queries[0], 1)
    honest = draw_query_split(every_query, SEED, SHARE)
    flipped_role = (
        SplitRole.REPORTING
        if honest.role_of(seed_queries[0]) is SplitRole.TUNING
        else SplitRole.TUNING
    )
    tampered = QuerySplit(
        SEED, SHARE, {**honest.roles, f"{seed_queries[0].query_id}-p0": flipped_role}
    )

    assert find_straddling_clusters(every_query, tampered) == (seed_queries[0].query_id,)


# ---- the runner-side guard ----------------------------------------------------------------------


def test_selection_may_use_tuning_queries() -> None:
    queries = seeds("PL", 20, QueryClass.POINT_LOOKUP)
    split = draw_query_split(queries, SEED, SHARE)
    tuning = [query for query in queries if split.role_of(query) is SplitRole.TUNING]

    require_selection_on_tuning_split(split, tuning)


def test_selection_is_refused_a_reporting_query() -> None:
    queries = seeds("PL", 20, QueryClass.POINT_LOOKUP)
    split = draw_query_split(queries, SEED, SHARE)
    reporting = next(query for query in queries if split.role_of(query) is SplitRole.REPORTING)

    with pytest.raises(SelectionSplitViolationError, match=reporting.query_id):
        require_selection_on_tuning_split(split, [reporting])
