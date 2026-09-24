"""Controls are built by the identifier a plan names, as arms are, from their own registry."""

from __future__ import annotations

import pytest

from bakeoff.adapters.classical_detector import build_classical_detector
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.control_registry import (
    ControlDependencies,
    build_control,
    register_control,
    registered_control_ids,
)
from bakeoff.domain.errors import InvalidConfigurationError, UnknownArmError
from bakeoff.domain.protocol import ProtocolConstants
from fake_classifier import FakeClassifier


@pytest.fixture
def dependencies(protocol: ProtocolConstants) -> ControlDependencies:
    return ControlDependencies(
        protocol=protocol,
        event_store=InMemoryEventStore(),
        clock=SystemClock(),
        new_classifier=FakeClassifier,
    )


@pytest.mark.usefixtures("composition")
def test_the_composition_root_registers_both_controls() -> None:
    assert registered_control_ids() == ("c1_classical", "c2_rules_floor")


@pytest.mark.usefixtures("composition")
def test_a_registered_control_is_built_by_its_identifier(
    dependencies: ControlDependencies,
) -> None:
    assert build_control("c1_classical", dependencies, {}).control_id == "c1_classical"


@pytest.mark.usefixtures("composition")
def test_an_unknown_control_is_refused_naming_the_registered_ones(
    dependencies: ControlDependencies,
) -> None:
    with pytest.raises(UnknownArmError, match="available: c1_classical, c2_rules_floor"):
        build_control("c9_nothing", dependencies, {})


@pytest.mark.usefixtures("composition")
def test_a_control_is_registered_once() -> None:
    with pytest.raises(InvalidConfigurationError, match="already registered"):
        register_control("c1_classical")(build_classical_detector)
