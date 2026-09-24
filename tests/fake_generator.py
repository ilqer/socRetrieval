"""A deterministic stand-in for a generator, so mode E runs end to end with no model at all.

It reads the evidence ids out of the prompt, cites every one of them and calls the case malicious,
or abstains when it was shown nothing. That is enough to drive the whole mode-E path and check
what reached the prompt, and it is emphatically not a model: it never reads the question.
"""

from __future__ import annotations

import re

from bakeoff.domain.prompts import Prompt
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import GenerationResult, Verdict, VerdictClassification

EVIDENCE_ID = re.compile(r"^\[([^\]]+)\] ", re.MULTILINE)


class FakeGenerator:
    def __init__(self) -> None:
        self.prompts: list[Prompt] = []

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model_version(self) -> str:
        return "fake-generator"

    def generate(self, query: EvaluationQuery, prompt: Prompt) -> GenerationResult:
        self.prompts.append(prompt)
        shown = tuple(EVIDENCE_ID.findall(prompt.user_text))
        return GenerationResult(
            query_id=query.query_id,
            verdict=Verdict(
                classification=(
                    VerdictClassification.MALICIOUS if shown else VerdictClassification.BENIGN
                ),
                confidence=0.5,
                cited_event_ids=shown,
                answer_set=(),
                rationale="fake",
                has_abstained=not shown,
            ),
            input_token_count=len(prompt.full_text.split()),
            output_token_count=10,
            generation_latency_ms=1.0,
            provider=self.provider,
            model_version=self.model_version,
        )
