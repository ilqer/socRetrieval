"""Each distinct document text is embedded once per sweep, and every build still pays for it.

The cache exists for speed; the rule it must not break is the cost column. A configuration that
follows another over the same texts gets its vectors for free, and the table must still say what
building its index costs on this box.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from bakeoff.adapters.cached_embedding_model import CachedEmbeddingModel
from bakeoff.application.ports import DocumentEmbeddings
from fake_embedding_model import SECONDS_PER_DOCUMENT, FakeEmbeddingModel


class CountingEmbeddingModel(FakeEmbeddingModel):
    """The fake, keeping every document text and query it was actually asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.documents_embedded: list[str] = []
        self.queries_embedded: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> DocumentEmbeddings:
        self.documents_embedded.extend(texts)
        return super().embed_documents(texts)

    def embed_query(self, text: str, instruction_prefix: str | None) -> np.ndarray:
        self.queries_embedded.append(text)
        return super().embed_query(text, instruction_prefix)


def test_a_text_is_embedded_once_however_many_builds_ask_for_it() -> None:
    inner = CountingEmbeddingModel()
    cached = CachedEmbeddingModel(inner)

    first = cached.embed_documents(["sshd accepted", "cron opened"])
    second = cached.embed_documents(["cron opened", "sshd accepted", "nginx restarted"])

    assert inner.documents_embedded == ["sshd accepted", "cron opened", "nginx restarted"]
    np.testing.assert_array_equal(second.vectors[0], first.vectors[1])
    np.testing.assert_array_equal(second.vectors[1], first.vectors[0])


def test_a_remembered_vector_is_charged_what_embedding_it_cost() -> None:
    cached = CachedEmbeddingModel(CountingEmbeddingModel())
    texts = ["sshd accepted password for alice", "cron"]

    fresh = cached.embed_documents(texts)
    remembered = cached.embed_documents(texts)

    assert fresh.embedding_seconds == pytest.approx(SECONDS_PER_DOCUMENT * 2)
    assert remembered.embedding_seconds == pytest.approx(fresh.embedding_seconds)


def test_a_batch_is_charged_its_measured_seconds_shared_by_length() -> None:
    cached = CachedEmbeddingModel(CountingEmbeddingModel())
    cached.embed_documents(["a" * 30, "b" * 10])

    longer = cached.embed_documents(["a" * 30])
    shorter = cached.embed_documents(["b" * 10])

    assert longer.embedding_seconds == pytest.approx(SECONDS_PER_DOCUMENT * 2 * 0.75)
    assert shorter.embedding_seconds == pytest.approx(SECONDS_PER_DOCUMENT * 2 * 0.25)


def test_a_text_repeated_in_one_call_is_embedded_once_and_charged_per_position() -> None:
    inner = CountingEmbeddingModel()
    cached = CachedEmbeddingModel(inner)

    embedded = cached.embed_documents(["same line", "same line"])

    assert inner.documents_embedded == ["same line"]
    assert embedded.vectors.shape == (2, cached.dimensions)
    assert embedded.embedding_seconds == pytest.approx(SECONDS_PER_DOCUMENT * 2)


def test_queries_are_never_remembered_because_their_time_is_latency() -> None:
    inner = CountingEmbeddingModel()
    cached = CachedEmbeddingModel(inner)

    cached.embed_query("who logged in", None)
    cached.embed_query("who logged in", None)

    assert inner.queries_embedded == ["who logged in", "who logged in"]


def test_nothing_to_embed_is_an_empty_matrix_of_the_right_width() -> None:
    cached = CachedEmbeddingModel(CountingEmbeddingModel())

    embedded = cached.embed_documents([])

    assert embedded.vectors.shape == (0, cached.dimensions)
    assert embedded.embedding_seconds == 0.0
