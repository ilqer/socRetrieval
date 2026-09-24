"""Qwen3-Reranker's frame, score, ranking and batching, with no model and no torch present.

The model half is a fake reading one token per character, so a test can decode exactly what the
model was handed. What the real model is for, judging a log event against an analyst's question,
is what no fake can show; that belongs on the box against the downloaded weights.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import pytest

from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.qwen3_reranker import (
    FRAME_PREFIX,
    FRAME_SUFFIX,
    INPUT_WINDOW_TOKENS,
    RERANK_INSTRUCTION,
    Qwen3Reranker,
    answer_token_ids,
    choose_device,
    format_query_document_pair,
    rank_to_depth,
    yes_probability,
)
from bakeoff.adapters.sentence_transformers_models import ENCODE_BATCH_PADDED_TOKENS
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.retrieval import IndexedDocument, ScoredDocument
from bakeoff.entrypoints import compose
from bakeoff.entrypoints.compose import (
    ENCODE_BATCH_PADDED_TOKENS_VARIABLE,
    Composition,
    arm_dependencies,
)

MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
QUERY = "Which account did www-data switch to with su?"
EIGHT_LONG_CANDIDATES = tuple(IndexedDocument(f"d{letter}", letter * 3000) for letter in "abcdefgh")


class CharacterModel:
    """Stands in for the tokeniser and the causal model together: one token per character, no
    special tokens, and a "yes" logit looked up by the document a row ends with, against a "no"
    logit of zero. Keeps every batch it was handed."""

    def __init__(self, yes_logit_by_document: Mapping[str, float] | None = None) -> None:
        self.batches: list[list[list[int]]] = []
        self._yes_logit_by_document = dict(yes_logit_by_document or {})

    def frame_token_ids(self, texts: Sequence[str]) -> list[list[int]]:
        return [[ord(character) for character in text] for text in texts]

    def pair_token_ids(self, pairs: Sequence[str], max_tokens: int) -> list[list[int]]:
        return [ids[:max_tokens] for ids in self.frame_token_ids(pairs)]

    def yes_no_logits(self, rows: Sequence[list[int]]) -> list[tuple[float, float]]:
        self.batches.append([list(row) for row in rows])
        return [(0.0, self._yes_logit_by_document.get(document_in(row), 0.0)) for row in rows]


class Tokeniser:
    """The two vocabulary calls `answer_token_ids` makes, over a vocabulary given by hand."""

    unk_token_id = None

    def __init__(self, id_by_token: Mapping[str, int]) -> None:
        self._id_by_token = id_by_token

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._id_by_token.get(token)


def decoded(row: Sequence[int]) -> str:
    return "".join(chr(token_id) for token_id in row)


def document_in(row: Sequence[int]) -> str:
    return decoded(row).removesuffix(FRAME_SUFFIX).split("<Document>: ")[-1]


def reranker_over(model: CharacterModel) -> Qwen3Reranker:
    return Qwen3Reranker(MODEL_ID, load_model=lambda _model_id: model)


def refuse_to_load(model_id: str) -> CharacterModel:
    pytest.fail(f"{model_id} was loaded")


def test_a_pair_reads_instruction_then_query_then_document() -> None:
    assert format_query_document_pair(QUERY, "su: session opened for user root") == (
        f"<Instruct>: {RERANK_INSTRUCTION}\n"
        f"<Query>: {QUERY}\n"
        "<Document>: su: session opened for user root"
    )


def test_the_model_reads_the_pair_inside_the_frame() -> None:
    model = CharacterModel()

    reranker_over(model).rerank(QUERY, [IndexedDocument("d1", "su to root")], depth=1)

    [[row]] = model.batches
    assert decoded(row) == (
        FRAME_PREFIX + format_query_document_pair(QUERY, "su to root") + FRAME_SUFFIX
    )


def test_a_document_longer_than_the_window_loses_its_tail_and_keeps_the_frame() -> None:
    model = CharacterModel()
    too_long = "x" * (INPUT_WINDOW_TOKENS * 2)

    reranker_over(model).rerank(QUERY, [IndexedDocument("d1", too_long)], depth=1)

    [[row]] = model.batches
    assert len(row) == INPUT_WINDOW_TOKENS
    assert decoded(row).startswith(FRAME_PREFIX + format_query_document_pair(QUERY, "x"))
    assert decoded(row).endswith("x" + FRAME_SUFFIX)


def test_even_logits_are_an_even_chance() -> None:
    assert yes_probability(no_logit=0.0, yes_logit=0.0) == 0.5


def test_yes_three_times_as_likely_as_no_scores_three_quarters() -> None:
    assert yes_probability(no_logit=0.0, yes_logit=math.log(3)) == pytest.approx(0.75)


def test_only_the_gap_between_the_logits_matters() -> None:
    assert yes_probability(no_logit=7.0, yes_logit=7.0 + math.log(3)) == pytest.approx(0.75)


def test_a_decisive_answer_does_not_overflow() -> None:
    assert yes_probability(no_logit=0.0, yes_logit=1000.0) == 1.0
    assert yes_probability(no_logit=1000.0, yes_logit=0.0) == 0.0


def test_candidates_are_ranked_best_first_and_cut_to_depth() -> None:
    candidates = [IndexedDocument("a", ""), IndexedDocument("b", ""), IndexedDocument("c", "")]

    ranked = rank_to_depth(candidates, [0.2, 0.9, 0.5], depth=2)

    assert ranked == (ScoredDocument("b", 0.9), ScoredDocument("c", 0.5))


def test_equal_scores_are_ordered_by_document_id_not_by_arrival() -> None:
    candidates = [IndexedDocument("z", ""), IndexedDocument("m", ""), IndexedDocument("a", "")]

    ranked = rank_to_depth(candidates, [0.5, 0.5, 0.5], depth=3)

    assert [hit.document_id for hit in ranked] == ["a", "m", "z"]


def test_each_candidate_is_scored_by_its_probability_of_yes() -> None:
    model = CharacterModel({"su to root": math.log(3), "cron ran": 0.0})
    candidates = [IndexedDocument("d1", "cron ran"), IndexedDocument("d2", "su to root")]

    ranked = reranker_over(model).rerank(QUERY, candidates, depth=2)

    assert [hit.document_id for hit in ranked] == ["d2", "d1"]
    assert [hit.score for hit in ranked] == pytest.approx([0.75, 0.5])


def test_batches_hold_no_more_padded_tokens_than_the_embedding_path() -> None:
    model = CharacterModel()
    candidates = [IndexedDocument(f"d{n:02d}", "y" * (500 * n)) for n in range(1, 21)]

    ranked = reranker_over(model).rerank(QUERY, candidates, depth=len(candidates))

    assert len(model.batches) > 1
    assert all(
        len(batch) * max(len(row) for row in batch) <= ENCODE_BATCH_PADDED_TOKENS
        for batch in model.batches
        if len(batch) > 1
    )
    assert sum(len(batch) for batch in model.batches) == len(candidates)
    assert sorted(hit.document_id for hit in ranked) == [item.document_id for item in candidates]


def reranked_under(budget: int) -> tuple[tuple[ScoredDocument, ...], list[int]]:
    """The eight long candidates ranked under a batch budget, and the size of each batch."""
    model = CharacterModel(
        {candidate.text: float(place) for place, candidate in enumerate(EIGHT_LONG_CANDIDATES)}
    )
    reranker = Qwen3Reranker(
        MODEL_ID, load_model=lambda _model_id: model, encode_batch_padded_tokens=budget
    )
    ranked = reranker.rerank(QUERY, EIGHT_LONG_CANDIDATES, depth=len(EIGHT_LONG_CANDIDATES))
    return ranked, [len(batch) for batch in model.batches]


def test_a_lower_budget_makes_smaller_batches_and_the_same_ranking() -> None:
    """About 3,400 tokens each: all eight share one batch at the default budget, two at 8,192."""
    default_ranking, default_batch_sizes = reranked_under(ENCODE_BATCH_PADDED_TOKENS)
    lowered_ranking, lowered_batch_sizes = reranked_under(8192)

    assert default_batch_sizes == [8]
    assert lowered_batch_sizes == [2, 2, 2, 2]
    assert lowered_ranking == default_ranking


def test_the_budget_the_environment_sets_reaches_the_reranker(
    composition: Composition, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = CharacterModel()

    class CharacterModelReranker(Qwen3Reranker):
        def __init__(self, model_id: str, encode_batch_padded_tokens: int) -> None:
            super().__init__(
                model_id,
                load_model=lambda _model_id: model,
                encode_batch_padded_tokens=encode_batch_padded_tokens,
            )

    monkeypatch.setattr(compose, "Qwen3Reranker", CharacterModelReranker)
    monkeypatch.setenv(ENCODE_BATCH_PADDED_TOKENS_VARIABLE, "8192")
    reranker = arm_dependencies(composition, InMemoryEventStore()).new_reranker(
        {"rerank_model": MODEL_ID}
    )

    reranker.rerank(QUERY, EIGHT_LONG_CANDIDATES, depth=8)

    assert [len(batch) for batch in model.batches] == [2, 2, 2, 2]


def test_a_reranker_refuses_an_empty_budget() -> None:
    with pytest.raises(InvalidConfigurationError, match="at least one padded token"):
        Qwen3Reranker(MODEL_ID, load_model=refuse_to_load, encode_batch_padded_tokens=0)


def test_no_candidates_is_an_empty_ranking_and_loads_nothing() -> None:
    reranker = Qwen3Reranker(MODEL_ID, load_model=refuse_to_load)

    assert reranker.rerank(QUERY, [], depth=5) == ()


def test_the_model_is_loaded_on_the_first_rerank_and_only_once() -> None:
    loaded_model_ids: list[str] = []

    def load(model_id: str) -> CharacterModel:
        loaded_model_ids.append(model_id)
        return CharacterModel()

    reranker = Qwen3Reranker(MODEL_ID, load_model=load)
    assert reranker.model_id == MODEL_ID
    assert loaded_model_ids == []

    reranker.rerank(QUERY, [IndexedDocument("d1", "su to root")], depth=1)
    reranker.rerank(QUERY, [IndexedDocument("d2", "cron ran")], depth=1)

    assert loaded_model_ids == [MODEL_ID]


def test_a_visible_gpu_is_used() -> None:
    assert choose_device(is_cuda_build=True, is_cuda_visible=True) == "cuda"


def test_a_cuda_build_that_sees_no_gpu_is_refused_rather_than_run_on_the_cpu() -> None:
    with pytest.raises(InvalidConfigurationError, match="sees no GPU"):
        choose_device(is_cuda_build=True, is_cuda_visible=False)


def test_a_cpu_only_build_runs_on_the_cpu() -> None:
    assert choose_device(is_cuda_build=False, is_cuda_visible=False) == "cpu"


def test_the_answers_are_looked_up_as_no_then_yes() -> None:
    assert answer_token_ids(Tokeniser({"yes": 11, "no": 7})) == (7, 11)


def test_a_tokeniser_without_a_yes_token_is_refused() -> None:
    with pytest.raises(InvalidConfigurationError, match="'yes'"):
        answer_token_ids(Tokeniser({"no": 7}))
