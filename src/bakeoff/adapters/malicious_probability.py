"""How likely the model held `malicious` against `benign` where it wrote its classification.

Read from the server's token log probabilities (`WrittenToken`) at the first token of the reply's
`classification` value: the chance of every listed token there that begins `malicious`, over the
chance of every one that begins either label. The token written there counts, listed or not. A
label the server did not list among its likeliest tokens counts as nothing, so with only the
written label listed the answer is 0 or 1; `TOP_LOGPROBS_ASKED_FOR` keeps that rare.

It is recorded beside each case's outcome (`verdict_per_case/malicious_probability`) and never read
into the verdict: the verdict is what the model wrote, and the false-negative rate counts it. What
the number adds is how close a benign label on an attack came to being malicious.

The value is found where the verdict parser would find it: after any closed reasoning block, as a
key of a JSON object, which `"classification": "` quoted inside a string value cannot be, since a
quote inside a JSON string is escaped. The value written there must be the one the verdict was read
as, or the probability would describe another label than the one scored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Final

from bakeoff.adapters.openai_compatible_chat import WrittenToken
from bakeoff.domain.verdicts import VerdictClassification

TOP_LOGPROBS_ASKED_FOR: Final = 5
"""How many of the likeliest tokens the server is asked for at each position."""

_CLASSIFICATION_VALUE = re.compile(r'[{,]\s*"classification"\s*:\s*"')
_REASONING_BLOCK_CLOSING = "</think>"
_MALICIOUS = VerdictClassification.MALICIOUS.value
_BENIGN = VerdictClassification.BENIGN.value


def malicious_probability_of(
    written_tokens: Sequence[WrittenToken], classification: VerdictClassification
) -> float | None:
    """None when the reply's tokens came without log probabilities, or when the classification
    the verdict was read as cannot be found written in them."""
    text = "".join(written.token for written in written_tokens)
    reasoning_end = text.rfind(_REASONING_BLOCK_CLOSING)
    search_from = 0 if reasoning_end == -1 else reasoning_end + len(_REASONING_BLOCK_CLOSING)
    found = _CLASSIFICATION_VALUE.search(text, search_from)
    if found is None or not text.startswith(f'{classification.value}"', found.end()):
        return None
    value_start = found.end()
    token_start = 0
    for written in written_tokens:
        token_end = token_start + len(written.token)
        if token_end > value_start:
            return _share_of_malicious(written, text[token_start:value_start])
        token_start = token_end
    return None


def _share_of_malicious(written: WrittenToken, written_before_value: str) -> float | None:
    """`written_before_value` is what the token wrote ahead of the value, an opening quote or
    nothing, which every token listed at its position must also write to begin a label. None
    only where every chance was too small for a float to hold."""
    chance_by_token = {listed.token: math.exp(listed.logprob) for listed in written.top_logprobs}
    chance_by_token.setdefault(written.token, math.exp(written.logprob))

    def chance_of(label: str) -> float:
        return sum(
            chance
            for token, chance in chance_by_token.items()
            if _begins(token, written_before_value, label)
        )

    malicious, benign = chance_of(_MALICIOUS), chance_of(_BENIGN)
    if malicious + benign == 0.0:
        return None
    return malicious / (malicious + benign)


def _begins(token: str, written_before_value: str, label: str) -> bool:
    """Whether writing `token` here starts writing `label`: a first piece of it, or all of it and
    what follows (`malicious"`). The two labels share no first letter, so no token begins both."""
    if not token.startswith(written_before_value):
        return False
    rest = token[len(written_before_value) :]
    return bool(rest) and (label.startswith(rest) or rest.startswith(label))
