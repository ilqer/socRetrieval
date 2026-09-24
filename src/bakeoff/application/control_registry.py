"""Controls register by key, as arms do, and are built by the mode-E control run.

C1 and C2 fill `Detector` rather than `Retriever`, so they cannot sit in the arm registry: a plan
names them by `arm_id` and `run controls` builds each from that string. That caller is what this
module waited for (ARCHITECTURE.md section 6: an abstraction is justified by a named axis, and "a
control by name" had no caller until mode E). Adding a control is one new file and one line in
the composition root, as adding an arm is.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from bakeoff.application.ports import Classifier, Clock, Detector, EventStore
from bakeoff.domain.errors import InvalidConfigurationError, UnknownArmError
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue


@dataclass(frozen=True, slots=True)
class ControlDependencies:
    """What the composition root hands a control, as against what a run configuration chooses.

    The mirror of `ArmDependencies`. The classifier arrives as a factory because C1 fits one per
    cut of the rung, and a shared instance would carry one cut's fit into the next.
    """

    protocol: ProtocolConstants
    event_store: EventStore
    clock: Clock
    new_classifier: Callable[[Mapping[str, ProtocolValue]], Classifier]


type ControlFactory = Callable[[ControlDependencies, Mapping[str, ProtocolValue]], Detector]

_CONTROL_FACTORIES: dict[str, ControlFactory] = {}


def register_control(control_id: str) -> Callable[[ControlFactory], ControlFactory]:
    """Attach a factory to a control identifier at import time."""

    def attach(factory: ControlFactory) -> ControlFactory:
        if not control_id:
            raise InvalidConfigurationError("a control needs an identifier")
        if control_id in _CONTROL_FACTORIES:
            raise InvalidConfigurationError(f"{control_id} is already registered")
        _CONTROL_FACTORIES[control_id] = factory
        return factory

    return attach


def build_control(
    control_id: str, dependencies: ControlDependencies, options: Mapping[str, ProtocolValue]
) -> Detector:
    """Construct a registered control, or fail naming what is actually available."""
    try:
        factory = _CONTROL_FACTORIES[control_id]
    except KeyError as absent:
        available = ", ".join(registered_control_ids()) or "nothing yet"
        raise UnknownArmError(
            f"no control registered as {control_id}; available: {available}"
        ) from absent
    return factory(dependencies, options)


def registered_control_ids() -> tuple[str, ...]:
    return tuple(sorted(_CONTROL_FACTORIES))


def is_registered_control(control_id: str) -> bool:
    return control_id in _CONTROL_FACTORIES
