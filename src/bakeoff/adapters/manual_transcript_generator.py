"""Mode E by hand, through a hosted chat subscription (ARCHITECTURE 6.2).

Each case's prompt is written, in batches, to `<directory>/prompts/batch-NNN.md`. Paste each case
into a new chat on its own, and paste each reply, whole and unedited, into
`<directory>/responses/batch-NNN.json` as `{"<case id>": "<reply text>", ...}`. The next run reads
the replies through the same schema check a served model's reply gets, and fails loudly on a
malformed one rather than dropping the case.

A case id is the query id and a digest of the prompt (`PL-0001#3f2a9c1e`): one query is put to
every arm, each with its own evidence, so the query id alone names several prompts. The digest is
the prompt's own, so a rerun that builds the same prompt finds the same reply.

One case per chat keeps the prompt identical to the local server's: batching is only how many
cases one file holds, so the manual effort stays bounded. The batches are numbered in the order the
runner asks for cases, which is fixed for a given plan, selection and query set, so a rerun finds
its replies where the first run put its prompts.

**Recorded limitation.** A hosted chat is not an API call at temperature 0, and it reports neither
latency nor tokens. Latency is recorded as zero. Tokens are counted with the `TokenCounter` this
path is given, so the counts are measured, in the units of the tokeniser named for the run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bakeoff.adapters.verdict_response import VerdictResponse, read_verdict
from bakeoff.application.ports import TokenCounter
from bakeoff.domain.errors import (
    AwaitingManualResponseError,
    InvalidConfigurationError,
    VerdictSchemaViolationError,
)
from bakeoff.domain.prompts import Prompt
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import GenerationResult

PROVIDER = "manual-transcript"
CASE_DIGEST_LENGTH = 8
PROMPTS_DIRECTORY = "prompts"
RESPONSES_DIRECTORY = "responses"


class ManualTranscriptGenerator:
    """Fills `Generator`; it is a Protocol, so nothing here imports it to implement it."""

    def __init__(
        self,
        directory: Path,
        cases_per_batch: int,
        model_version: str,
        token_counter: TokenCounter,
    ) -> None:
        if cases_per_batch < 1:
            raise InvalidConfigurationError("a batch holds at least one case")
        if not model_version.strip():
            raise InvalidConfigurationError(
                "name the hosted model and the date, e.g. 'claude.ai Opus 5.5 2026-09-24': the "
                "manifest records it because nothing else can"
            )
        self._directory = directory
        self._cases_per_batch = cases_per_batch
        self._model_version = model_version
        self._token_counter = token_counter
        self._cases_asked_for = 0
        self._pending_by_batch: dict[str, list[tuple[str, Prompt]]] = {}

    @property
    def provider(self) -> str:
        return PROVIDER

    @property
    def model_version(self) -> str:
        return self._model_version

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        batch = f"batch-{self._cases_asked_for // self._cases_per_batch:03d}"
        self._cases_asked_for += 1
        case_id = case_id_of(query, prompt)
        reply = self._reply_to(case_id, batch)
        if reply is None:
            self._write_pending(batch, case_id, prompt)
            raise AwaitingManualResponseError(
                f"{case_id}: its prompt is in {self._prompts_path(batch)}; paste the reply into "
                f"{self._responses_path(batch)} under {case_id!r}"
            )
        return GenerationResult(
            query_id=query.query_id,
            verdict=read_verdict(VerdictResponse(query_id=query.query_id, raw_text=reply)),
            input_token_count=self._token_counter.count(prompt.full_text),
            output_token_count=self._token_counter.count(reply),
            generation_latency_ms=0.0,
            provider=PROVIDER,
            model_version=self._model_version,
        )

    def _reply_to(self, case_id: str, batch: str) -> str | None:
        path = self._responses_path(batch)
        if not path.is_file():
            return None
        try:
            replies = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as malformed:
            raise VerdictSchemaViolationError(f"{path} is not valid JSON: {malformed}") from None
        if not isinstance(replies, dict):
            raise VerdictSchemaViolationError(f"{path} holds {{case id: reply text}}")
        reply = replies.get(case_id)
        if reply is None:
            return None
        if not isinstance(reply, str):
            raise VerdictSchemaViolationError(
                f"{path}: the reply to {case_id} is pasted as text, the whole reply"
            )
        return reply

    def _write_pending(self, batch: str, case_id: str, prompt: Prompt) -> None:
        pending = self._pending_by_batch.setdefault(batch, [])
        pending.append((case_id, prompt))
        path = self._prompts_path(batch)
        path.parent.mkdir(parents=True, exist_ok=True)
        sections = [
            f"# {batch}: {len(pending)} cases waiting for a reply",
            "",
            "Paste each case into a new chat on its own. Paste each reply, whole and unedited, "
            f"into `{self._responses_path(batch)}` as a JSON object from case id to reply text.",
        ]
        for waiting_case_id, waiting_prompt in pending:
            sections += ["", f"## {waiting_case_id}", "", "```", waiting_prompt.full_text]
            sections += ["```"]
        path.write_text("\n".join(sections) + "\n", encoding="utf-8", newline="\n")

    def _prompts_path(self, batch: str) -> Path:
        return self._directory / PROMPTS_DIRECTORY / f"{batch}.md"

    def _responses_path(self, batch: str) -> Path:
        return self._directory / RESPONSES_DIRECTORY / f"{batch}.json"


def case_id_of(query: EvaluationQuery, prompt: Prompt) -> str:
    digest = hashlib.sha256(prompt.full_text.encode("utf-8")).hexdigest()[:CASE_DIGEST_LENGTH]
    return f"{query.query_id}#{digest}"
