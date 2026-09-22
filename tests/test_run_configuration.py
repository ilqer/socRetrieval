from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import RunConfiguration
from bakeoff.entrypoints.compose import Composition


def _perturbed(value: Any) -> Any:
    if isinstance(value, QueryClass):
        return QueryClass.CHAIN if value is not QueryClass.CHAIN else QueryClass.PRECEDENT
    if isinstance(value, Mapping):
        return {**value, "added": "value"}
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    return f"{value}-changed"


def test_every_held_constant_name_is_a_field_on_the_run_configuration(
    protocol: ProtocolConstants,
) -> None:
    """The hash is derived from this type, so the protocol's list must not drift away from it."""
    declared = set(protocol.require_texts("held_constant"))
    present = {field.name for field in fields(RunConfiguration)}
    assert declared <= present, sorted(declared - present)


def test_the_config_hash_is_stable(composition: Composition) -> None:
    run = composition.reference_run
    assert run.config_hash == run.config_hash


def test_changing_any_single_field_changes_the_hash(composition: Composition) -> None:
    """A setting that does not reach the hash lets two different runs pool together."""
    run = composition.reference_run
    baseline = run.config_hash
    for field in fields(RunConfiguration):
        changed = dataclasses.replace(run, **{field.name: _perturbed(getattr(run, field.name))})
        assert changed.config_hash != baseline, field.name


def test_an_empty_field_is_refused(composition: Composition) -> None:
    with pytest.raises(InvalidConfigurationError, match="corpus_id"):
        dataclasses.replace(composition.reference_run, corpus_id="  ")


def test_the_reference_run_reports_what_later_phases_must_fill(composition: Composition) -> None:
    run = composition.reference_run
    assert not run.is_fully_resolved
    assert "rung_manifest_hash" in run.unresolved_field_names
    assert "corpus_record_id" not in run.unresolved_field_names


def test_the_cell_is_the_corpus_class_and_rung_the_arms_are_compared_in(
    composition: Composition,
) -> None:
    run = composition.reference_run
    assert run.cell_id == f"{run.corpus_id}/{run.query_class.value}/{run.rung_size}"
    assert run.arm_cell_id == f"{run.cell_id}/{run.arm_id}"
