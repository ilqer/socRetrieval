"""The primary mode-E generator: an instruct model served on the GPU box (ARCHITECTURE 6.2).

Spoken to over the OpenAI-compatible chat endpoint that llama.cpp's `llama-server`, Ollama,
LM Studio and vLLM all serve, with the standard library only, so no client SDK enters the lock.
Temperature and the output cap are the protocol's (`generator.temperature`,
`generator.max_output_tokens`), which is what makes this path reproducible where a hosted chat is
not. Token counts are the server's own `usage`: a server that does not report them is refused
rather than estimated for. The request carries a timeout, because on 2026-09-24 a network read with
none hung a sweep for good.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.adapters.verdict_response import VerdictResponse, read_verdict
from bakeoff.application.ports import Clock
from bakeoff.domain.errors import GeneratorUnavailableError, InvalidConfigurationError
from bakeoff.domain.prompts import Prompt
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import GenerationResult

PROVIDER = "local-server"
COMPLETIONS_PATH = "/v1/chat/completions"


@dataclass(frozen=True, slots=True)
class LocalServerOptions:
    """ARCHITECTURE 7's `GeneratorOptions` for this implementation."""

    base_url: str
    """Where the server listens, e.g. `http://127.0.0.1:8080`."""
    model: str
    """The name the server knows the model by; recorded as the model version."""
    temperature: float
    max_output_tokens: int
    timeout_seconds: float

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise InvalidConfigurationError(f"the server url {self.base_url!r} is not http(s)")
        if not self.model.strip():
            raise InvalidConfigurationError("the local server needs the model name it serves")
        if self.timeout_seconds <= 0:
            raise InvalidConfigurationError("a request without a timeout can hang a run for good")


class LocalServerGenerator:
    """Fills `Generator`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, options: LocalServerOptions, clock: Clock) -> None:
        self._options = options
        self._clock = clock

    @property
    def provider(self) -> str:
        return PROVIDER

    @property
    def model_version(self) -> str:
        return self._options.model

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        started_seconds = self._clock.monotonic_seconds()
        completion = self._complete(prompt)
        elapsed_ms = (self._clock.monotonic_seconds() - started_seconds) * 1000.0
        content, input_token_count, output_token_count = _read_completion(query, completion)
        return GenerationResult(
            query_id=query.query_id,
            verdict=read_verdict(VerdictResponse(query_id=query.query_id, raw_text=content)),
            input_token_count=input_token_count,
            output_token_count=output_token_count,
            generation_latency_ms=elapsed_ms,
            provider=PROVIDER,
            model_version=self._options.model,
        )

    def _complete(self, prompt: Prompt) -> object:
        body = {
            "model": self._options.model,
            "messages": [
                {"role": "system", "content": prompt.system_text},
                {"role": "user", "content": prompt.user_text},
            ],
            "temperature": self._options.temperature,
            "max_tokens": self._options.max_output_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self._options.base_url.rstrip("/") + COMPLETIONS_PATH,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._options.timeout_seconds) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as failure:
            raise GeneratorUnavailableError(
                f"{self._options.base_url}: no completion ({failure})"
            ) from failure


def _read_completion(query: EvaluationQuery, completion: object) -> tuple[str, int, int]:
    """The reply text and the server's own token counts, or a refusal naming what was missing."""
    try:
        if not isinstance(completion, Mapping):
            raise TypeError("the reply is not an object")
        content = completion["choices"][0]["message"]["content"]
        usage = completion["usage"]
        input_token_count = usage["prompt_tokens"]
        output_token_count = usage["completion_tokens"]
    except (KeyError, IndexError, TypeError) as absent:
        raise GeneratorUnavailableError(
            f"{query.query_id}: the server's reply lacks a message or its token usage ({absent}); "
            "token counts are measured, never estimated"
        ) from absent
    if not isinstance(content, str) or not all(
        isinstance(count, int) for count in (input_token_count, output_token_count)
    ):
        raise GeneratorUnavailableError(f"{query.query_id}: the server's reply is malformed")
    return content, input_token_count, output_token_count
