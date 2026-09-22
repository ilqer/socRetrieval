"""What the composition root hands a control, as against what a run configuration chooses.

The mirror of `ArmDependencies`, and deliberately not a registry: two controls exist and nothing
yet builds one from a string, so there is no identifier to look up (ARCHITECTURE.md section 6 —
an abstraction is justified by a named axis, and "a control by name" has no caller until the
mode-E runner in phase 6). When it does, this is where `build_control` goes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from bakeoff.application.ports import Classifier, Clock, EventStore
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue


@dataclass(frozen=True, slots=True)
class ControlDependencies:
    protocol: ProtocolConstants
    event_store: EventStore
    clock: Clock
    new_classifier: Callable[[Mapping[str, ProtocolValue]], Classifier]
