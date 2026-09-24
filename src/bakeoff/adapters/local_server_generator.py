"""The primary mode-E generator: an instruct model served on the GPU box (ARCHITECTURE 6.2).

Reached through `openai_compatible_chat`, at the protocol's temperature and output cap
(`generator.temperature`, `generator.max_output_tokens`), which is what makes this path
reproducible where a hosted chat is not.

A reply the server stopped for any reason but its own end (`finish_reason` other than `stop`,
typically `length` at the output cap) is refused, never read: a reasoning model cut off mid-thought
can hold a complete draft verdict inside its reasoning, which would be scored as its answer. A
server that sends no `finish_reason` is still read, because some OpenAI-compatible servers leave
it out; for those, `read_verdict`'s refusal of an unclosed reasoning block is the remaining guard.

Asked for them (`LocalServerOptions.top_logprobs`), the server's token log probabilities give how
likely the model held `malicious` where it wrote its label (`malicious_probability`), which the
generation carries beside the verdict it was read as.
"""

from __future__ import annotations

from typing import Final

from bakeoff.adapters.malicious_probability import malicious_probability_of
from bakeoff.adapters.openai_compatible_chat import (
    ChatMessage,
    LocalServerOptions,
    complete_chat,
    served_model_identity,
)
from bakeoff.adapters.verdict_response import VerdictResponse, read_verdict
from bakeoff.application.ports import Clock
from bakeoff.domain.errors import VerdictSchemaViolationError
from bakeoff.domain.prompts import Prompt
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import GenerationResult

PROVIDER = "local-server"
_FINISHED_AT_ITS_OWN_END: Final = "stop"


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
        return served_model_identity(self._options)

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
        if completion.finish_reason not in (None, _FINISHED_AT_ITS_OWN_END):
            raise VerdictSchemaViolationError(
                f"{query.query_id}: the server ended the reply for {completion.finish_reason!r}, "
                f"not at its own end (output cap {self._options.max_output_tokens} tokens); a "
                "cut-off reply is not read as a verdict"
            )
        verdict = read_verdict(
            VerdictResponse(query_id=query.query_id, raw_text=completion.content)
        )
        return GenerationResult(
            query_id=query.query_id,
            verdict=verdict,
            input_token_count=completion.input_token_count,
            output_token_count=completion.output_token_count,
            generation_latency_ms=elapsed_ms,
            provider=PROVIDER,
            model_version=served_model_identity(self._options),
            malicious_probability=malicious_probability_of(
                completion.written_tokens, verdict.classification
            ),
        )
