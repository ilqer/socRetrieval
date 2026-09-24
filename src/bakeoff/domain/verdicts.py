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
    malicious_probability: float | None = None
    """How likely the model held `malicious` against `benign` where it wrote the classification,
    from the server's token log probabilities; None where none were asked for or sent. Kept beside
    the verdict and never read into it: the verdict is what the model wrote."""


@dataclass(frozen=True, slots=True)
class TokenPrices:
    """What a thousand tokens costs, so `cost_per_case` needs no price of its own.

    The protocol holds no price: there is no API key, and a model served on the box is free at the
    margin, so every generator this project can run prices at zero (`free`). The prices live here
    rather than in `protocol.toml` because they are a property of who serves the model, not of the
    experiment, and freezing one as a protocol constant would move the config hash between rungs
    the day a provider changes its rate card. When an API key does arrive, fill these in and the
    column fills in with it; what the box actually spends is `gpu_seconds_per_case`.
    """

    input_per_thousand: float
    output_per_thousand: float

    def __post_init__(self) -> None:
        if self.input_per_thousand < 0 or self.output_per_thousand < 0:
            raise InvalidConfigurationError("a token price cannot be negative")

    @classmethod
    def free(cls) -> TokenPrices:
        """A local server and the fake: the money cost of a case is zero and says so."""
        return cls(input_per_thousand=0.0, output_per_thousand=0.0)

    def of(self, input_token_count: int, output_token_count: int) -> float:
        return (
            input_token_count * self.input_per_thousand
            + output_token_count * self.output_per_thousand
        ) / 1000
