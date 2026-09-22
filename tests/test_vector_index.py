"""Exact flat cosine over L2-normalised vectors (protocol `dense.*`).

No approximation anywhere: `dense.search_type` is `exact_flat` because an ANN index would add a
recall confound that belongs to the index rather than to the arm under measurement.
"""

from __future__ import annotations

import numpy as np
import pytest

from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.domain.errors import IndexBuildError


def matrix(*rows: tuple[float, ...]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def test_the_nearest_vector_by_cosine_ranks_first() -> None:
    index = NumpyVectorIndex()
    index.build(["d1", "d2", "d3"], matrix((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))

    hits = index.search(np.array([1.0, 0.0], dtype=np.float32), depth=3)

    assert [hit.document_id for hit in hits] == ["d1", "d3", "d2"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(2**-0.5)


def test_length_does_not_decide_the_ranking() -> None:
    """Cosine on l2-normalised vectors: a document ten times longer is the same direction."""
    index = NumpyVectorIndex()
    index.build(["short", "long"], matrix((1.0, 0.0), (10.0, 0.0)))

    hits = index.search(np.array([1.0, 0.0], dtype=np.float32), depth=2)

    assert hits[0].score == pytest.approx(hits[1].score)
    assert [hit.document_id for hit in hits] == ["long", "short"]


def test_the_search_is_cut_to_the_depth_asked_for() -> None:
    index = NumpyVectorIndex()
    index.build(["d1", "d2", "d3"], matrix((1.0, 0.0), (0.9, 0.1), (0.8, 0.2)))

    assert len(index.search(np.array([1.0, 0.0], dtype=np.float32), depth=2)) == 2


def test_a_search_before_a_build_has_nothing_to_search() -> None:
    with pytest.raises(IndexBuildError, match="search before build"):
        NumpyVectorIndex().search(np.array([1.0, 0.0], dtype=np.float32), depth=1)


def test_one_identifier_per_vector_or_the_ranking_names_the_wrong_document() -> None:
    with pytest.raises(IndexBuildError, match="2 identifiers"):
        NumpyVectorIndex().build(["d1", "d2"], matrix((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))


def test_a_zero_vector_cannot_be_normalised_and_is_refused() -> None:
    """It has no direction, so its cosine against anything is undefined rather than zero."""
    with pytest.raises(IndexBuildError, match="zero vector"):
        NumpyVectorIndex().build(["d1", "d2"], matrix((1.0, 0.0), (0.0, 0.0)))


def test_the_index_reports_what_it_holds() -> None:
    index = NumpyVectorIndex()

    statistics = index.build(["d1", "d2"], matrix((1.0, 0.0), (0.0, 1.0)))

    assert statistics.document_count == 2
    assert statistics.size_bytes == 2 * 2 * 4
