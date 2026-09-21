"""Nested rungs drawn from one corpus as whole units at the corpus's native anomaly ratio.

Three rules must hold together and each breaks silently if forgotten (ARCHITECTURE.md section 9):
whole units only, a constant native anomaly ratio, and strict nesting.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from bakeoff.domain.errors import (
    InvalidConfigurationError,
    RungNestingViolationError,
    RungUnreachableError,
)


class UnitKind(Enum):
    BENIGN_SESSION = "benign_session"
    LABELLED_ATTACK_STEP = "labelled_attack_step"


@dataclass(frozen=True, slots=True)
class SamplingUnit:
    """An indivisible group of events: a benign session or one labelled step of an attack run."""

    unit_id: str
    kind: UnitKind
    event_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.event_ids:
            raise InvalidConfigurationError(f"unit {self.unit_id} holds no events")

    @property
    def is_attack(self) -> bool:
        return self.kind is UnitKind.LABELLED_ATTACK_STEP


@dataclass(frozen=True, slots=True)
class RungSelection:
    rung_size: int
    unit_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    attack_event_count: int

    def __post_init__(self) -> None:
        if self.attack_event_count > len(self.event_ids):
            raise InvalidConfigurationError("a rung cannot hold more attack events than events")

    @property
    def anomaly_ratio(self) -> float:
        return self.attack_event_count / len(self.event_ids)


def subsample_preserving_anomaly_ratio(
    units: Iterable[SamplingUnit],
    rung_sizes: Sequence[int],
    seed: int,
    pinned_unit_ids: Sequence[str] = (),
    pinned_from_rung: Mapping[str, int] | None = None,
) -> tuple[RungSelection, ...]:
    """Draws every rung from one seeded permutation of the units, so the rungs are nested.

    A rung takes the pinned units and the units of the rung below it first, then continues down
    each permutation while the unit fits its attack and benign budgets. The budgets only grow with
    the rung. A skipping fill would look tighter on the ratio but would let a unit that fitted the
    small rung fail to fit the large one, breaking nesting; so a fill stops at the first unit that
    does not fit and the ratio lands within one unit of its target.

    Pinned units are the bedrock a query needs; they count against the budgets rather than being
    added on top. `pinned_unit_ids` are present at every rung. `pinned_from_rung` maps a unit to
    the smallest rung that must hold it, and it is present at that rung and every larger one, so
    the bedrock of a query used only at 10k does not crowd the 1k rung. Every rung also keeps the
    units of the rung below it, so nesting holds however much bedrock a larger rung pins; if the
    bedrock and the smaller rung's draw do not fit together, that is an error, not a silent drop.
    """
    ordered_units = sorted(units, key=lambda unit: unit.unit_id)
    pinned_from = dict(pinned_from_rung or {})
    _require_valid_request(ordered_units, rung_sizes, [*pinned_unit_ids, *pinned_from])
    by_id = {unit.unit_id: unit for unit in ordered_units}

    attack_units = [unit for unit in ordered_units if unit.is_attack]
    benign_units = [unit for unit in ordered_units if not unit.is_attack]
    shuffler = random.Random(seed)
    shuffler.shuffle(attack_units)
    shuffler.shuffle(benign_units)

    attack_total = sum(len(unit.event_ids) for unit in attack_units)
    benign_total = sum(len(unit.event_ids) for unit in benign_units)
    corpus_total = attack_total + benign_total

    selections: list[RungSelection] = []
    units_of_the_smaller_rung: set[str] = set()
    for rung_size in rung_sizes:
        pinned = (
            set(pinned_unit_ids)
            | {unit_id for unit_id, smallest in pinned_from.items() if smallest <= rung_size}
            | units_of_the_smaller_rung
        )
        attack_budget = _round_half_up(attack_total * rung_size, corpus_total)
        benign_budget = rung_size - attack_budget
        if attack_budget > attack_total or benign_budget > benign_total:
            raise RungUnreachableError(
                f"a rung of {rung_size} needs {attack_budget} attack and {benign_budget} benign "
                f"events; the corpus holds {attack_total} and {benign_total}"
            )
        drawn_units = _fill_within_budget(
            attack_units, attack_budget, pinned, by_id
        ) + _fill_within_budget(benign_units, benign_budget, pinned, by_id)
        units_of_the_smaller_rung = {unit.unit_id for unit in drawn_units}
        selections.append(
            RungSelection(
                rung_size=rung_size,
                unit_ids=tuple(unit.unit_id for unit in drawn_units),
                event_ids=tuple(event_id for unit in drawn_units for event_id in unit.event_ids),
                attack_event_count=sum(
                    len(unit.event_ids) for unit in drawn_units if unit.is_attack
                ),
            )
        )
    drawn_rungs = tuple(selections)
    check_rungs_are_nested(drawn_rungs)
    return drawn_rungs


def check_rungs_are_nested(selections: Sequence[RungSelection]) -> None:
    """RungsAreNested: each rung is a subset of the next larger one."""
    rungs_by_size = sorted(selections, key=lambda selection: selection.rung_size)
    for smaller, larger in zip(rungs_by_size, rungs_by_size[1:], strict=False):
        missing = set(smaller.event_ids) - set(larger.event_ids)
        if missing:
            raise RungNestingViolationError(
                f"{len(missing)} events of the {smaller.rung_size} rung are absent from the "
                f"{larger.rung_size} rung, for example {sorted(missing)[:3]}"
            )


def _fill_within_budget(
    permuted_units: Sequence[SamplingUnit],
    event_budget: int,
    pinned: set[str],
    by_id: dict[str, SamplingUnit],
) -> list[SamplingUnit]:
    chosen = [unit for unit in permuted_units if unit.unit_id in pinned]
    used = sum(len(unit.event_ids) for unit in chosen)
    if used > event_budget:
        raise RungUnreachableError(
            f"pinned units and the smaller rung's units hold {used} events of one kind; the "
            f"rung's budget for it is {event_budget}"
        )
    for unit in permuted_units:
        if unit.unit_id in pinned:
            continue
        if used + len(unit.event_ids) > event_budget:
            break
        chosen.append(by_id[unit.unit_id])
        used += len(unit.event_ids)
    return chosen


def _round_half_up(numerator: int, denominator: int) -> int:
    return (2 * numerator + denominator) // (2 * denominator)


def _require_valid_request(
    ordered_units: Sequence[SamplingUnit],
    rung_sizes: Sequence[int],
    pinned_unit_ids: Sequence[str],
) -> None:
    unit_ids = [unit.unit_id for unit in ordered_units]
    if len(set(unit_ids)) != len(unit_ids):
        raise InvalidConfigurationError("unit identifiers repeat")
    if not rung_sizes or rung_sizes[0] <= 0:
        raise InvalidConfigurationError("rung sizes must be positive")
    if any(later <= earlier for earlier, later in zip(rung_sizes, rung_sizes[1:], strict=False)):
        raise InvalidConfigurationError(f"rung sizes must strictly ascend: {list(rung_sizes)}")
    unknown = set(pinned_unit_ids) - set(unit_ids)
    if unknown:
        raise InvalidConfigurationError(f"pinned units name no unit: {sorted(unknown)}")
    if not any(unit.is_attack for unit in ordered_units):
        raise InvalidConfigurationError("no attack events, so there is no native anomaly ratio")
