"""Encode batches sized by padded tokens rather than by count.

A session window can run to tens of thousands of tokens, and 32 of them in one batch is what ran
the card out of memory. These run without torch: the batching is arithmetic on token counts.
"""

from __future__ import annotations

import pytest

from bakeoff.adapters.sentence_transformers_models import (
    ENCODE_BATCH_PADDED_TOKENS,
    SentenceTransformerEmbeddingModel,
    batches_within_token_budget,
    cut_width,
)
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.entrypoints.compose import (
    ENCODE_BATCH_PADDED_TOKENS_VARIABLE,
    encode_batch_padded_tokens,
)


def padded_size(batch: list[int], token_counts: list[int]) -> int:
    return len(batch) * max(token_counts[position] for position in batch)


def test_every_document_is_embedded_exactly_once() -> None:
    token_counts = [300, 8000, 90, 12_000, 450, 7800, 5]

    batches = batches_within_token_budget(token_counts, 16_000)

    assert sorted(position for batch in batches for position in batch) == list(range(7))


def test_no_batch_of_several_documents_pads_past_the_budget() -> None:
    token_counts = [7792, 4890, 1260, 1260, 900, 350, 350, 120, 91, 91, 60]

    batches = batches_within_token_budget(token_counts, 8192)

    assert all(padded_size(batch, token_counts) <= 8192 for batch in batches if len(batch) > 1)


def test_a_document_longer_than_the_budget_is_embedded_alone() -> None:
    token_counts = [200, 40_000, 200]

    batches = batches_within_token_budget(token_counts, 32_768)

    assert [1] in batches


def test_short_documents_share_a_batch() -> None:
    token_counts = [200] * 500

    batches = batches_within_token_budget(token_counts, 32_768)

    assert [len(batch) for batch in batches] == [163, 163, 163, 11]


def test_nothing_to_embed_is_no_batches() -> None:
    assert batches_within_token_budget([], 32_768) == []


def test_the_budget_is_the_default_when_the_environment_names_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENCODE_BATCH_PADDED_TOKENS_VARIABLE, raising=False)

    assert encode_batch_padded_tokens() == ENCODE_BATCH_PADDED_TOKENS


def test_the_environment_lowers_the_budget_for_a_shared_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENCODE_BATCH_PADDED_TOKENS_VARIABLE, "8192")

    assert encode_batch_padded_tokens() == 8192


@pytest.mark.parametrize("value", ["0", "-5", "8k", "1.5"])
def test_a_budget_that_is_not_a_positive_whole_number_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(ENCODE_BATCH_PADDED_TOKENS_VARIABLE, value)

    with pytest.raises(InvalidConfigurationError, match=ENCODE_BATCH_PADDED_TOKENS_VARIABLE):
        encode_batch_padded_tokens()


def test_the_embedding_model_refuses_an_empty_budget() -> None:
    with pytest.raises(InvalidConfigurationError):
        SentenceTransformerEmbeddingModel(
            model_id="any", dimensions=4, clock=SystemClock(), encode_batch_padded_tokens=0
        )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B"])
def test_a_matryoshka_family_is_cut_to_the_protocols_width(model_id: str) -> None:
    """Qwen3-Embedding-4B returns 2,560 dimensions and is trained to be read at 1,024."""
    assert cut_width(model_id, 1024) == 1024


def test_any_other_model_is_taken_whole_and_refused_if_it_is_the_wrong_width() -> None:
    assert cut_width("BAAI/bge-m3", 1024) is None
