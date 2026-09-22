"""How a lexical list and a dense list become one (protocol `fusion.*`).

Two ways, because the sources disagree and the protocol sweeps both. They differ in what they
trust: reciprocal rank fusion reads only the position a document reached, and the convex
combination reads the scores after putting each list on its own [0, 1] scale. BM25 scores and
cosine similarities share no units, so anything that adds them unnormalised is measuring the two
retrievers' score distributions rather than their rankings.

A document that only one list found keeps that list's contribution and takes nothing from the
other. Dropping it would make fusion an intersection, which is the one thing neither leg asked
for: the whole point of a hybrid is that the legs find different things.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.retrieval import ScoredDocument


class FusionMethod(Enum):
    RECIPROCAL_RANK = "rrf"
    CONVEX = "convex_combination_min_max_normalised"


@dataclass(frozen=True, slots=True)
class FusionOptions:
    method: FusionMethod
    rrf_k: int
    dense_weight: float

    def __post_init__(self) -> None:
        if self.rrf_k <= 0:
            raise InvalidConfigurationError(f"rrf_k {self.rrf_k} is not positive")
        if not 0.0 <= self.dense_weight <= 1.0:
            raise InvalidConfigurationError(
                f"dense weight {self.dense_weight} is outside [0, 1] and so is not convex"
            )

    @classmethod
    def from_protocol(
        cls,
        protocol: ProtocolConstants,
        method: FusionMethod | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
    ) -> FusionOptions:
        """The protocol's values with the sweep's own on top, named as the protocol names them."""
        return cls(
            method=method or FusionMethod(protocol.require_text("fusion.method")),
            rrf_k=rrf_k if rrf_k is not None else protocol.require_integer("fusion.rrf_k"),
            dense_weight=(
                dense_weight
                if dense_weight is not None
                else protocol.require_decimal("fusion.convex_dense_weight")
            ),
        )

    @classmethod
    def from_arm_options(
        cls, protocol: ProtocolConstants, options: Mapping[str, ProtocolValue]
    ) -> FusionOptions:
        method = options.get("fusion_method")
        return cls.from_protocol(
            protocol,
            method=FusionMethod(str(method)) if method is not None else None,
            rrf_k=_swept_number(options, "rrf_k", int),
            dense_weight=_swept_number(options, "convex_dense_weight", float),
        )


def _swept_number[Number: (int, float)](
    options: Mapping[str, ProtocolValue], name: str, number: type[Number]
) -> Number | None:
    """One numeric sweep axis off the arm's options, or None to take the protocol's own value."""
    value = options.get(name)
    if value is None:
        return None
    if isinstance(value, tuple | Mapping):
        raise InvalidConfigurationError(f"{name}={value!r} is not a single number")
    return number(value)


def fuse(
    lexical: Sequence[ScoredDocument],
    dense: Sequence[ScoredDocument],
    options: FusionOptions,
) -> tuple[ScoredDocument, ...]:
    """One ranked list from two, by whichever method the protocol is set to."""
    if options.method is FusionMethod.RECIPROCAL_RANK:
        combined = _reciprocal_rank(lexical, dense, options.rrf_k)
    else:
        combined = _convex(lexical, dense, options.dense_weight)
    fused = [
        ScoredDocument(document_id=document_id, score=score)
        for document_id, score in combined.items()
    ]
    # Ties broken by identifier so a ranking never depends on the order the legs arrived in.
    fused.sort(key=lambda hit: (-hit.score, hit.document_id))
    return tuple(fused)


def _reciprocal_rank(
    lexical: Sequence[ScoredDocument], dense: Sequence[ScoredDocument], rrf_k: int
) -> dict[str, float]:
    """Position only. A document's contribution from a list it is absent from is nothing."""
    combined: dict[str, float] = {}
    for leg in (lexical, dense):
        for rank, hit in enumerate(leg, start=1):
            combined[hit.document_id] = combined.get(hit.document_id, 0.0) + 1.0 / (rrf_k + rank)
    return combined


def _convex(
    lexical: Sequence[ScoredDocument], dense: Sequence[ScoredDocument], dense_weight: float
) -> dict[str, float]:
    lexical_scores = _min_max_normalised(lexical)
    dense_scores = _min_max_normalised(dense)
    combined: dict[str, float] = {}
    for document_id in {*lexical_scores, *dense_scores}:
        combined[document_id] = dense_weight * dense_scores.get(document_id, 0.0) + (
            1.0 - dense_weight
        ) * lexical_scores.get(document_id, 0.0)
    return combined


def _min_max_normalised(leg: Sequence[ScoredDocument]) -> dict[str, float]:
    """Each list onto its own [0, 1], so the two are added in the same units.

    A list whose scores are all equal has no range to divide by. Every one of them is the best
    that list found, so every one of them normalises to 1.0 rather than to 0.0, which would throw
    away a leg that was confident about everything it returned.
    """
    if not leg:
        return {}
    scores = [hit.score for hit in leg]
    lowest, highest = min(scores), max(scores)
    if highest == lowest:
        return {hit.document_id: 1.0 for hit in leg}
    return {hit.document_id: (hit.score - lowest) / (highest - lowest) for hit in leg}
