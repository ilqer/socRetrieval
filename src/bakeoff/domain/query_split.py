"""The tuning and reporting split of the ground-truth queries (ARCHITECTURE.md section 16.1).

Drawn once per class and corpus with the protocol's fixed seed, by seed cluster so paraphrases of
one seed never straddle it, and never redrawn: redrawing after seeing results is selection on the
reporting split by another route.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from bakeoff.domain.errors import InvalidConfigurationError, SelectionSplitViolationError
from bakeoff.domain.queries import EvaluationQuery

_SHARE_SCALE = 1_000_000
"""Shares are rounded on integers, because a float such as 0.3 * 5 is not reliably 1.5."""


class SplitRole(Enum):
    TUNING = "tuning"
    REPORTING = "reporting"


@dataclass(frozen=True, slots=True)
class QuerySplit:
    """Which side of the split each query sits on, plus the seed and share it was drawn with."""

    seed: int
    tuning_share: float
    roles: Mapping[str, SplitRole]

    def __post_init__(self) -> None:
        if not 0.0 <= self.tuning_share <= 1.0:
            raise InvalidConfigurationError(f"tuning share {self.tuning_share} is outside [0, 1]")
        object.__setattr__(self, "roles", MappingProxyType(dict(self.roles)))

    def role_of(self, query: EvaluationQuery) -> SplitRole:
        try:
            return self.roles[query.query_id]
        except KeyError as absent:
            raise InvalidConfigurationError(
                f"the split assigns no side to {query.query_id}"
            ) from absent


def draw_query_split(
    queries: Iterable[EvaluationQuery], seed: int, tuning_share: float
) -> QuerySplit:
    """Assigns whole seed clusters to the tuning or reporting side, separately for every corpus
    and query class.

    Each stratum shuffles its own sorted cluster identifiers with a generator seeded from the
    protocol seed and the stratum, so the result depends on neither the order the queries arrive in
    nor on any other stratum. The tuning side takes the protocol share of the clusters, rounded
    half up: paraphrases are not counted again, since they are not independent (protocol 4.4).
    """
    every_query = list(queries)
    _require_unique_identifiers(every_query)
    clusters_by_stratum = _clusters_by_stratum(every_query)

    tuning_clusters: set[str] = set()
    for (corpus_id, class_name), cluster_ids in clusters_by_stratum.items():
        ordered = sorted(cluster_ids)
        random.Random(f"{seed}|{corpus_id}|{class_name}").shuffle(ordered)
        tuning_count = _rounded_share(tuning_share, len(ordered))
        tuning_clusters.update(ordered[:tuning_count])

    return QuerySplit(
        seed=seed,
        tuning_share=tuning_share,
        roles={
            query.query_id: (
                SplitRole.TUNING if query.cluster_id in tuning_clusters else SplitRole.REPORTING
            )
            for query in every_query
        },
    )


def find_straddling_clusters(
    queries: Iterable[EvaluationQuery], split: QuerySplit
) -> tuple[str, ...]:
    """Clusters whose members sit on both sides: the reporting split would hold a paraphrase of
    something the configuration was tuned on."""
    roles_by_cluster: dict[str, set[SplitRole]] = defaultdict(set)
    for query in queries:
        roles_by_cluster[query.cluster_id].add(split.role_of(query))
    return tuple(sorted(cluster for cluster, roles in roles_by_cluster.items() if len(roles) > 1))


def require_selection_on_tuning_split(
    split: QuerySplit, queries: Iterable[EvaluationQuery]
) -> None:
    """The runner-side guard: configuration selection may read tuning queries only.

    Selecting on the queries that are reported is the failure the split exists to prevent, and it
    is independent of how large the sweep was.
    """
    reporting_queries = sorted(
        query.query_id for query in queries if split.role_of(query) is not SplitRole.TUNING
    )
    if reporting_queries:
        raise SelectionSplitViolationError(
            f"configuration selection was given reporting queries: {reporting_queries[:5]}"
        )


def _require_unique_identifiers(queries: list[EvaluationQuery]) -> None:
    seen: set[str] = set()
    for query in queries:
        if query.query_id in seen:
            raise InvalidConfigurationError(f"query identifier {query.query_id} appears twice")
        seen.add(query.query_id)


def _clusters_by_stratum(queries: list[EvaluationQuery]) -> dict[tuple[str, str], set[str]]:
    clusters: dict[tuple[str, str], set[str]] = defaultdict(set)
    stratum_of_cluster: dict[str, tuple[str, str]] = {}
    for query in queries:
        stratum = (query.corpus_id, query.query_class.value)
        first_stratum = stratum_of_cluster.setdefault(query.cluster_id, stratum)
        if first_stratum != stratum:
            raise InvalidConfigurationError(
                f"cluster {query.cluster_id} spans {first_stratum} and {stratum}: a paraphrase "
                "must share "
                "its seed's corpus and class, or the split cannot keep the cluster whole"
            )
        clusters[stratum].add(query.cluster_id)
    return clusters


def _rounded_share(share: float, cluster_count: int) -> int:
    scaled_share = round(share * _SHARE_SCALE)
    return (scaled_share * cluster_count + _SHARE_SCALE // 2) // _SHARE_SCALE
