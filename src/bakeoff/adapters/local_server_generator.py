"""The primary mode-E generator: an instruct model served on the GPU box (ARCHITECTURE 6.2).

Reached through `openai_compatible_chat`, at the protocol's temperature and output cap
(`generator.temperature`, `generator.max_output_tokens`), which is what makes this path
reproducible where a hosted chat is not.
"""

from __future__ import annotations

from bakeoff.adapters.openai_compatible_chat import ChatMessage, LocalServerOptions, complete_chat
from bakeoff.adapters.verdict_response import VerdictResponse, read_verdict
from bakeoff.application.ports import Clock
from bakeoff.domain.prompts import Prompt
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import GenerationResult

PROVIDER = "local-server"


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
        completion = complete_chat(
            self._options,
            (
                ChatMessage(role="system", content=prompt.system_text),
                ChatMessage(role="user", content=prompt.user_text),
            ),
            asked_for=query.query_id,
        )
        elapsed_ms = (self._clock.monotonic_seconds() - started_seconds) * 1000.0
        return GenerationResult(
            query_id=query.query_id,
            verdict=read_verdict(
                VerdictResponse(query_id=query.query_id, raw_text=completion.content)
            ),
            input_token_count=completion.input_token_count,
            output_token_count=completion.output_token_count,
            generation_latency_ms=elapsed_ms,
            provider=PROVIDER,
            model_version=self._options.model,
        )
