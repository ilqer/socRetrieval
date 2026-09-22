from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from bakeoff.application import arm_registry
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.entrypoints.compose import Composition, compose, register_every_arm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def config_directory() -> Path:
    return PROJECT_ROOT / "config"


@pytest.fixture(scope="session")
def fixture_root() -> Path:
    return FIXTURE_ROOT


@pytest.fixture(scope="session")
def composition(config_directory: Path) -> Composition:
    return compose(config_directory)


@pytest.fixture(scope="session")
def protocol(composition: Composition) -> ProtocolConstants:
    return composition.protocol


@pytest.fixture
def empty_arm_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A registry holding nothing, whatever ran before this test.

    Every arm module is imported first. Clearing a registry that a later import would refill makes
    the emptiness depend on test order, which is how this fixture becomes intermittent.
    """
    register_every_arm()
    monkeypatch.setattr(arm_registry, "_ARM_FACTORIES", {})
    yield
