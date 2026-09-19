from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError


class VerdictClassification(Enum):
    BENIGN = "benign"
    MALICIOUS = "malicious"


@dataclass(frozen=True, slots=True)
class Verdict:
    """What the generator concluded. The prompt's schema block is generated from this type."""

    classification: VerdictClassification
    confidence: float
    cited_event_ids: tuple[str, ...]
    answer_set: tuple[str, ...]
    rationale: str
    has_abstained: bool

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise InvalidConfigurationError(f"confidence {self.confidence} is outside [0, 1]")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    query_id: str
    verdict: Verdict
    input_token_count: int
    output_token_count: int
    generation_latency_ms: float
    provider: str
    model_version: str
