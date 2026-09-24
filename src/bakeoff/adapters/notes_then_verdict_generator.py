"""Mode E in two calls to the served model: notes on the events first, the verdict second.

Shown exactly the gold events (C0), Qwen3-8B labelled 8 of 10 attacks benign in one call while
answering the question right. The one-call reply opens with its classification, so the leading
hypothesis is that the model commits to a label before it has said what the events show. This
generator asks that first, one line per event it would cite (`event_notes_prompt`), and then puts
the verdict prompt to the model with those notes after the events (`prompt_with_event_notes`).

It fills `Generator` as `LocalServerGenerator` does, and that generator makes the second call, so
the runner, the trail and the scorer see one generation per case and read it as they read any
other. What the case cost is both calls: the server's token usage of each added together, and the
wall clock of each, because cost is additive (ARCHITECTURE 20). A reply refused at the second call
is the case's unreadable reply and says what the first call cost, which the run adds to it.

Notes the server cut off (`finish_reason` other than `stop`) are refused as the case's reply, for
`LocalServerGenerator`'s reason: a reply the model did not finish is not what it would have said.
Log probabilities, when asked for, are asked of the verdict call alone, where the label is written.

The model's recorded identity names both calls and the notes' wording (`EVENT_NOTES_PROMPT_ID`), so
a two-call run never shares a config hash with a one-call run and never pools with one.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Final

from bakeoff.adapters.local_server_generator import PROVIDER, LocalServerGenerator
from bakeoff.adapters.openai_compatible_chat import (
    ChatMessage,
    LocalServerOptions,
    complete_chat,
    served_model_identity,
)
from bakeoff.adapters.verdict_response import reply_without_reasoning
from bakeoff.application.ports import Clock
from bakeoff.domain.errors import VerdictSchemaViolationError
from bakeoff.domain.prompts import (
    EVENT_NOTES_PROMPT_ID,
    Prompt,
    event_notes_prompt,
    prompt_with_event_notes,
)
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import GenerationResult

NOTES_THEN_VERDICT_STAGES = 2
_FINISHED_AT_ITS_OWN_END: Final = "stop"


class NotesThenVerdictGenerator:
    """Fills `Generator`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(self, options: LocalServerOptions, clock: Clock) -> None:
        self._options = options
        self._clock = clock
        self._verdict_generator = LocalServerGenerator(options, clock)

    @property
    def provider(self) -> str:
        return PROVIDER

    @property
    def model_version(self) -> str:
        return (
            f"{served_model_identity(self._options)} verdict_stages={NOTES_THEN_VERDICT_STAGES} "
            f"notes={EVENT_NOTES_PROMPT_ID}"
        )

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        notes_prompt = event_notes_prompt(prompt)
        started_seconds = self._clock.monotonic_seconds()
        notes = complete_chat(
            replace(self._options, top_logprobs=None),
            (
                ChatMessage(role="system", content=notes_prompt.system_text),
                ChatMessage(role="user", content=notes_prompt.user_text),
            ),
            asked_for=query.query_id,
        )
        notes_ms = (self._clock.monotonic_seconds() - started_seconds) * 1000.0
        if notes.finish_reason not in (None, _FINISHED_AT_ITS_OWN_END):
            raise VerdictSchemaViolationError(
                f"{query.query_id}: the server ended the notes for {notes.finish_reason!r}, not "
                f"at their own end (output cap {self._options.max_output_tokens} tokens); cut-off "
                "notes are not put to the verdict call"
            )
        notes_text = reply_without_reasoning(query.query_id, notes.content)
        try:
            verdict = self._verdict_generator.generate(
                query, prompt_with_event_notes(prompt, notes_text)
            )
        except VerdictSchemaViolationError as refusal:
            raise VerdictSchemaViolationError(
                str(refusal),
                earlier_input_token_count=notes.input_token_count,
                earlier_output_token_count=notes.output_token_count,
            ) from refusal
        return replace(
            verdict,
            input_token_count=notes.input_token_count + verdict.input_token_count,
            output_token_count=notes.output_token_count + verdict.output_token_count,
            generation_latency_ms=notes_ms + verdict.generation_latency_ms,
            model_version=self.model_version,
        )
