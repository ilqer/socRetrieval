"""Encode batches sized by padded tokens rather than by count.

A session window can run to tens of thousands of tokens, and 32 of them in one batch is what ran
the card out of memory. These run without torch: the batching is arithmetic on token counts.
"""

from __future__ import annotations

from bakeoff.adapters.sentence_transformers_models import batches_within_token_budget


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
