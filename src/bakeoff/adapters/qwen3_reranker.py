"""Qwen3-Reranker, the protocol's default reranker, which the cross-encoder adapter cannot run.

The model is a causal language model, not a cross-encoder. It has no classification head: its
relevance score is the probability that it answers "yes" when asked, inside a fixed chat frame,
whether a document meets a query. `CrossEncoder` reads a classification head this checkpoint does
not have.

Only the model half needs torch. What the model reads and what its answer means (the frame, the
cut to the window, the batching, the probability and the ranking) is plain Python, tested with no
model present. torch and `transformers` are imported on the first rerank rather than at
construction, for the reason the dense stack's are (`sentence_transformers_models`).
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from typing import Any, Final

from bakeoff.adapters.sentence_transformers_models import (
    ENCODE_BATCH_PADDED_TOKENS,
    MISSING_EXTRA,
    batches_within_token_budget,
)
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.retrieval import IndexedDocument, ScoredDocument

FRAME_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
"""The model card's chat frame, verbatim. The model was trained to answer inside it, so a frame
reworded here would be scoring with a model nobody measured."""

FRAME_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
"""Opens the model's reply after an empty think block, so the next token is the answer: the score
is read at this suffix's last token."""

RERANK_INSTRUCTION = "Given a security analyst's question, retrieve log events that help answer it"
"""The task sentence inside the frame. Like the dense leg's instruction (`domain/dense_queries.py`)
the wording belongs to the model family rather than the protocol, and no source gives it. The card
recommends an instruction written for the task, and its own default names web-search passages,
which log events are not. Written in the family's form ("Given a ..., retrieve ... that ...") and
naming what the dense leg's names, so A4's two stages are asked about the same thing. "Help answer"
rather than "answer": a precedent or a chain is answered by several events together, and one event
alone is only part of the evidence."""

INPUT_WINDOW_TOKENS: Final = 8192
"""The longest input the model card's reference code scores, frame included. A longer pair is cut
to it (`Qwen3Reranker`). Four inputs this long fill one batch of the default budget,
`ENCODE_BATCH_PADDED_TOKENS`; under a budget this size or smaller, each goes alone."""


class _CausalLanguageModel:
    """The checkpoint and its tokeniser on their device: the one part of this module that needs
    torch, and the part a test replaces through `Qwen3Reranker`'s `load_model`.

    Frozen at load (`requires_grad_(False)`), so a forward builds no autograd graph and keeps no
    activations for a backward that never comes, without importing torch here for `no_grad`.
    """

    def __init__(self, tokeniser: Any, model: Any) -> None:
        self._tokeniser = tokeniser
        self._model = model
        self._no_token_id, self._yes_token_id = answer_token_ids(tokeniser)

    def frame_token_ids(self, texts: Sequence[str]) -> list[list[int]]:
        """As the model card encodes its frame: exactly the text, no special tokens added."""
        encoded = self._tokeniser(list(texts), add_special_tokens=False)["input_ids"]
        return [list(ids) for ids in encoded]

    def pair_token_ids(self, pairs: Sequence[str], max_tokens: int) -> list[list[int]]:
        """As the model card encodes a pair: with whatever special tokens the tokeniser adds, and
        cut at the tail to `max_tokens`, those tokens included.

        Not the frame's encoding: a Qwen3 tokeniser may append `<|endoftext|>` (the embedding
        model's does), and the reranker was scored with whatever its own adds.
        """
        encoded = self._tokeniser(list(pairs), truncation=True, max_length=max_tokens)
        return [list(ids) for ids in encoded["input_ids"]]

    def yes_no_logits(self, rows: Sequence[list[int]]) -> list[tuple[float, float]]:
        """Each row's logits for "no" and "yes" at its last position.

        The tokeniser pads on the left, so the last position is every row's own last token. Only
        that position's logits are computed: the whole vocabulary at every position is ~150k
        logits per token, around 10 GB for one full batch even in half precision. No key-value
        cache is kept, since nothing is generated after it.
        """
        batch = self._tokeniser.pad({"input_ids": list(rows)}, padding=True, return_tensors="pt")
        logits = self._model(
            **batch.to(self._model.device), logits_to_keep=1, use_cache=False
        ).logits
        answers = logits[:, -1, [self._no_token_id, self._yes_token_id]].float().tolist()
        return [(no_logit, yes_logit) for no_logit, yes_logit in answers]


def _load_causal_language_model(model_id: str) -> _CausalLanguageModel:
    try:
        # By name rather than by statement: mypy runs where torch is not installed, and torch is
        # not among the modules it is told to skip.
        torch = importlib.import_module("torch")
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    except ImportError as absent:
        raise InvalidConfigurationError(MISSING_EXTRA) from absent
    device = choose_device(
        is_cuda_build=torch.version.cuda is not None, is_cuda_visible=torch.cuda.is_available()
    )
    tokeniser = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model: Any = AutoModelForCausalLM.from_pretrained(model_id)
    return _CausalLanguageModel(tokeniser, model.to(device).eval().requires_grad_(False))


class Qwen3Reranker:
    """Fills `Reranker` for the Qwen3-Reranker family (protocol `rerank.model`).

    An input longer than `INPUT_WINDOW_TOKENS` is cut to it by dropping the document's tail. The
    frame is kept whole, because the score is read at its last token, and the query precedes the
    document, so it survives. Batches hold at most `encode_batch_padded_tokens` padded tokens, the
    budget the embedding model is handed, so the GPU sees one memory ceiling for both: a run that
    lowers it to share the card with a served model (`BAKEOFF_ENCODE_BATCH_PADDED_TOKENS`) lowers
    it for reranking too. Like the embedding model's, the budget changes memory, never a score.

    `load_model` turns a model identifier into the object that tokenises and scores; it is called
    on the first rerank, never at construction.
    """

    def __init__(
        self,
        model_id: str,
        load_model: Callable[[str], Any] = _load_causal_language_model,
        encode_batch_padded_tokens: int = ENCODE_BATCH_PADDED_TOKENS,
    ) -> None:
        if encode_batch_padded_tokens < 1:
            raise InvalidConfigurationError("a rerank batch holds at least one padded token")
        self._model_id = model_id
        self._load_model = load_model
        self._encode_batch_padded_tokens = encode_batch_padded_tokens
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def rerank(
        self, query_text: str, candidates: Sequence[IndexedDocument], depth: int
    ) -> tuple[ScoredDocument, ...]:
        if not candidates:
            return ()
        model = self._loaded()
        inputs = _frame_within_window(
            model,
            [format_query_document_pair(query_text, candidate.text) for candidate in candidates],
        )
        return rank_to_depth(
            candidates,
            _yes_probabilities(model, inputs, self._encode_batch_padded_tokens),
            depth,
        )

    def _loaded(self) -> Any:
        if self._model is None:
            self._model = self._load_model(self._model_id)
        return self._model


def format_query_document_pair(query_text: str, document_text: str) -> str:
    """The model card's layout of one pair, which the frame then surrounds."""
    return f"<Instruct>: {RERANK_INSTRUCTION}\n<Query>: {query_text}\n<Document>: {document_text}"


def yes_probability(no_logit: float, yes_logit: float) -> float:
    """The softmax over the two answers, read at "yes": the model card's score.

    Computed as the logistic of the gap between the logits, which is the same number and cannot
    overflow: a gap of a thousand is a certain answer, not an error.
    """
    gap = yes_logit - no_logit
    if gap >= 0:
        return 1.0 / (1.0 + math.exp(-gap))
    odds_of_yes = math.exp(gap)
    return odds_of_yes / (1.0 + odds_of_yes)


def rank_to_depth(
    candidates: Sequence[IndexedDocument], scores: Sequence[float], depth: int
) -> tuple[ScoredDocument, ...]:
    """Best first. Ties are broken by document id, so a ranking never depends on the order the
    pool arrived in."""
    ranked = sorted(
        (
            ScoredDocument(document_id=candidate.document_id, score=score)
            for candidate, score in zip(candidates, scores, strict=True)
        ),
        key=lambda hit: (-hit.score, hit.document_id),
    )
    return tuple(ranked[:depth])


def choose_device(*, is_cuda_build: bool, is_cuda_visible: bool) -> str:
    """The GPU when torch can see one.

    A CUDA build of torch that sees no GPU is on a box where one was expected, so it is refused:
    run on the CPU, a sweep would report hours of reranking as the reranker's latency. A CPU-only
    build is a machine with no GPU to expect.
    """
    if is_cuda_visible:
        return "cuda"
    if is_cuda_build:
        raise InvalidConfigurationError(
            "torch was built for CUDA and sees no GPU, so the reranker would run on the CPU; "
            "check the driver and CUDA_VISIBLE_DEVICES"
        )
    return "cpu"


def answer_token_ids(tokeniser: Any) -> tuple[int, int]:
    """The vocabulary ids of "no" and "yes", the two answers the score is read from.

    Looked up by name, as the model card does. A tokeniser without one of them gives no id at all
    (Qwen's has no unknown token) or its unknown token's, and either would read the score off some
    other token, so it is refused.
    """
    return _vocabulary_id(tokeniser, "no"), _vocabulary_id(tokeniser, "yes")


def _vocabulary_id(tokeniser: Any, answer: str) -> int:
    token_id = tokeniser.convert_tokens_to_ids(answer)
    if not isinstance(token_id, int) or token_id == tokeniser.unk_token_id:
        raise InvalidConfigurationError(
            f"the tokeniser has no token {answer!r}, and a Qwen3-Reranker score is read off the "
            'logits of "no" and "yes"; this is not a Qwen3-Reranker checkpoint'
        )
    return token_id


def _frame_within_window(model: Any, pairs: Sequence[str]) -> list[list[int]]:
    """Each pair inside the frame, as token ids, cut to the window at the document's tail.

    Framed as ids rather than as text, as the model card does: cutting the framed text would cut
    the suffix, and the score is read at the suffix's last token.
    """
    prefix_ids, suffix_ids = model.frame_token_ids([FRAME_PREFIX, FRAME_SUFFIX])
    pair_budget_tokens = INPUT_WINDOW_TOKENS - len(prefix_ids) - len(suffix_ids)
    return [
        prefix_ids + pair_ids + suffix_ids
        for pair_ids in model.pair_token_ids(pairs, pair_budget_tokens)
    ]


def _yes_probabilities(
    model: Any, inputs: Sequence[list[int]], batch_padded_tokens: int
) -> list[float]:
    """One probability per input, in input order, scored in batches of at most
    `batch_padded_tokens` padded tokens."""
    probability_by_position: dict[int, float] = {}
    for positions in batches_within_token_budget([len(ids) for ids in inputs], batch_padded_tokens):
        answers = model.yes_no_logits([inputs[position] for position in positions])
        for position, (no_logit, yes_logit) in zip(positions, answers, strict=True):
            probability_by_position[position] = yes_probability(no_logit, yes_logit)
    return [probability_by_position[position] for position in range(len(inputs))]
