"""Arms register by key. Adding one touches this module by a single line and nothing else.

The alternative is a mode string compared across the sweep runner, the scorer and the command line,
which is how a new variant comes to need edits in places nobody remembers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from bakeoff.application.ports import Retriever
from bakeoff.domain.errors import InvalidConfigurationError, UnknownArmError
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue

type ArmFactory = Callable[[ProtocolConstants, Mapping[str, ProtocolValue]], Retriever]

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
    arm_id: str, protocol: ProtocolConstants, options: Mapping[str, ProtocolValue]
) -> Retriever:
    """Construct a registered arm, or fail naming what is actually available."""
    try:
        factory = _ARM_FACTORIES[arm_id]
    except KeyError as absent:
        available = ", ".join(registered_arm_ids()) or "nothing yet"
        raise UnknownArmError(f"no arm registered as {arm_id}; available: {available}") from absent
    return factory(protocol, options)


def registered_arm_ids() -> tuple[str, ...]:
    return tuple(sorted(_ARM_FACTORIES))


def is_registered(arm_id: str) -> bool:
    return arm_id in _ARM_FACTORIES
