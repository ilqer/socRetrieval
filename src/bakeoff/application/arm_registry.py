"""Arms register by key. Adding one touches this module by a single line and nothing else.

The alternative is a mode string compared across the sweep runner, the scorer and the command line,
which is how a new variant comes to need edits in places nobody remembers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from bakeoff.application.ports import (
    AgentModel,
    Clock,
    EmbeddingModel,
    EventStore,
    LexicalIndex,
    Reranker,
    Retriever,
    TokenCounter,
    VectorIndex,
)
from bakeoff.domain.errors import InvalidConfigurationError, UnknownArmError
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue


@dataclass(frozen=True, slots=True)
class ArmDependencies:
    """What the composition root hands an arm, as against what a run configuration chooses.

    Options configure an arm; they cannot construct one. Every arm reads a slice from the store
    and times itself, and most build an index. Indexes arrive as factories rather than instances
    because an arm builds one per corpus slice, and a shared instance would carry the previous
    rung's documents into the next one.

    The index factory is handed the arm's options, because a lexical sweep moves what the index
    itself is - `lexical.k1`, `lexical.b`, `lexical.emit_subtokens`. The arm passes its options
    along and never learns which implementation it got. The dense, fusion and rerank factories
    follow the same rule for `dense.*`, `fusion.*` and `rerank.*`.

    Widened once for the whole dense family rather than per arm: A2 needs a vector index and a
    model, A3 needs those and a lexical index, A4 needs all four. One field per collaborator is
    what keeps `build_arm(arm_id, dependencies, options)` the entire registration contract.

    Widened again for A0, which builds no index at all and instead has to measure the rung against
    a model's context window. That is the one collaborator no existing field stands in for: an
    embedding model does not count tokens, and counting them anywhere else would mean an arm
    reaching past its dependencies for a tokeniser.
    """

    protocol: ProtocolConstants
    event_store: EventStore
    clock: Clock
    new_lexical_index: Callable[[Mapping[str, ProtocolValue]], LexicalIndex]
    new_vector_index: Callable[[Mapping[str, ProtocolValue]], VectorIndex]
    new_embedding_model: Callable[[Mapping[str, ProtocolValue]], EmbeddingModel]
    new_reranker: Callable[[Mapping[str, ProtocolValue]], Reranker]
    new_token_counter: Callable[[Mapping[str, ProtocolValue]], TokenCounter]
    new_agent_model: Callable[[Mapping[str, ProtocolValue]], AgentModel] = field(
        default=lambda _options: _no_agent_model()
    )
    """Widened for A5 and A6, whose retrieval is a model's loop of tool calls. A default rather
    than a required field: every other arm builds without one, and one that asked for it anyway
    is refused by name."""


type ArmFactory = Callable[[ArmDependencies, Mapping[str, ProtocolValue]], Retriever]

_ARM_FACTORIES: dict[str, ArmFactory] = {}


def register_arm(arm_id: str) -> Callable[[ArmFactory], ArmFactory]:
    """Attach a factory to an arm identifier at import time."""

    def attach(factory: ArmFactory) -> ArmFactory:
        if not arm_id:
            raise InvalidConfigurationError("an arm needs an identifier")
        if arm_id in _ARM_FACTORIES:
            raise InvalidConfigurationError(f"{arm_id} is already registered")
        _ARM_FACTORIES[arm_id] = factory
        return factory

    return attach


def build_arm(
    arm_id: str, dependencies: ArmDependencies, options: Mapping[str, ProtocolValue]
) -> Retriever:
    """Construct a registered arm, or fail naming what is actually available."""
    try:
        factory = _ARM_FACTORIES[arm_id]
    except KeyError as absent:
        available = ", ".join(registered_arm_ids()) or "nothing yet"
        raise UnknownArmError(f"no arm registered as {arm_id}; available: {available}") from absent
    return factory(dependencies, options)


def registered_arm_ids() -> tuple[str, ...]:
    return tuple(sorted(_ARM_FACTORIES))


def is_registered(arm_id: str) -> bool:
    return arm_id in _ARM_FACTORIES


def _no_agent_model() -> AgentModel:
    raise InvalidConfigurationError(
        "this arm needs an agent model and none was wired; A5 and A6 are built by the composition "
        "root with one"
    )
