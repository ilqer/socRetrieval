"""`bakeoff gold validate | split | shortcuts`: the ground truth is checked, its split is drawn
once, and what it gives away before any arm runs is measured.

`validate` exits 0 when every rule holds and 1 when any is violated, printing each violation
under the name of its rule, exactly as `corpus verify` does. It exits 2, through the shared
handler, when it cannot run at all.

`shortcuts` takes S3 and S4 of control C3 on the stored rungs and writes them for
`report tables`. A contaminated field or a leaking query is a finding to report, not a violation,
so it exits 0 whatever it finds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from bakeoff.adapters.query_record import read_query_file
from bakeoff.adapters.query_split_file import read_query_split, write_query_split
from bakeoff.adapters.shortcut_check_file import write_shortcut_check
from bakeoff.application.ground_truth_validation import (
    ClassFloor,
    GroundTruthScope,
    GroundTruthTargets,
    validate_ground_truth,
)
from bakeoff.application.shortcut_checks import check_ground_truth_shortcuts
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.query_split import SplitRole, draw_query_split
from bakeoff.domain.shortcut_check import (
    SINGLE_FIELD_ACCURACY_PATH,
    RungShortcutCheck,
    SingleFieldCheck,
)
from bakeoff.entrypoints.compose import FIXTURE_CORPUS_ID, Composition
from bakeoff.entrypoints.corpus_commands import (
    add_rung_arguments,
    add_shared_arguments,
    add_store_arguments,
    plan_corpus_work,
    stored_slices,
)


def register_gold_commands(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    gold = subcommands.add_parser(
        "gold", help="validate the ground truth, draw its split and measure its shortcuts"
    )
    actions = gold.add_subparsers(dest="action", required=True)

    validate = actions.add_parser("validate", help="check every query against the stored rungs")
    add_shared_arguments(validate)
    add_store_arguments(validate)
    add_rung_arguments(validate)
    validate.add_argument("--split", type=Path, default=None, help="a split file to check too")
    # Lowering a count is the command line's place in the resolution order (ARCHITECTURE.md 7):
    # a fixture of ten queries cannot meet the protocol's 150 per class, and says so. A value N
    # lowers every class; CLASS=N lowers one class the corpus cannot supply (protocol 4.4), and
    # that cell is reported as underpowered rather than padded.
    for flag in _FLOOR_FLAGS:
        validate.add_argument(
            f"--{flag.argument.replace('_', '-')}",
            action="append",
            default=None,
            metavar="N|CLASS=N",
            help="repeatable; a bare value applies to every class",
        )
    validate.set_defaults(run=_validate)

    split = actions.add_parser("split", help="draw the tuning and reporting split, once")
    split.add_argument("--queries", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True, help="refused if it already exists")
    split.set_defaults(run=_split)

    shortcuts = actions.add_parser(
        "shortcuts", help="take S3 and S4 of the shortcut check on the stored rungs"
    )
    add_shared_arguments(shortcuts)
    add_store_arguments(shortcuts)
    add_rung_arguments(shortcuts)
    shortcuts.add_argument(
        "--output",
        type=Path,
        required=True,
        help="the JSON file `report tables --shortcut-check` reads",
    )
    shortcuts.set_defaults(run=_shortcuts)


def _validate(composition: Composition, arguments: argparse.Namespace) -> int:
    if arguments.queries is None:
        raise InvalidConfigurationError("gold validate needs --queries")
    plan = plan_corpus_work(composition, arguments)
    slices = stored_slices(plan)
    scope = GroundTruthScope(
        corpus_id=plan.options.corpus_id,
        known_corpus_ids=frozenset(
            {FIXTURE_CORPUS_ID, *(entry.key for entry in composition.corpora)}
        ),
        events_by_rung={
            corpus_slice.rung_size: tuple(plan.store.read(corpus_slice)) for corpus_slice in slices
        },
    )
    every_query = read_query_file(arguments.queries)
    split = read_query_split(arguments.split) if arguments.split is not None else None

    report = validate_ground_truth(every_query, scope, _targets(composition, arguments), split)

    for violation in report.violations:
        print(f"{violation.rule}: {violation.detail}")
    if not report.passed:
        print(f"validation failed: {len(report.violations)} violations")
        return 1
    print(
        f"validation passed: {report.validated_query_count} queries at rungs "
        f"{', '.join(map(str, sorted(scope.events_by_rung)))}"
        + (
            f"; {report.unvalidated_query_count} for other corpora not validated"
            if report.unvalidated_query_count
            else ""
        )
    )
    return 0


def _shortcuts(composition: Composition, arguments: argparse.Namespace) -> int:
    if arguments.queries is None:
        raise InvalidConfigurationError(
            "gold shortcuts needs --queries: S4 reads each query's text, and the queries' bedrock "
            "names the rungs"
        )
    plan = plan_corpus_work(composition, arguments)
    check = check_ground_truth_shortcuts(
        plan.store, stored_slices(plan), plan.queries, composition.protocol
    )
    write_shortcut_check(arguments.output, check)
    accuracy_flag = composition.protocol.require_decimal(SINGLE_FIELD_ACCURACY_PATH)
    for rung in check.rungs:
        print(_single_field_summary(rung, SingleFieldCheck(rung.single_field_probe, accuracy_flag)))
        for query_class in QueryClass:
            used = [
                query.query_id
                for query in plan.queries
                if query.query_class is query_class
                and query.query_id in rung.leaked_terms_by_query_id
            ]
            if used:
                flagged = sum(1 for query_id in used if rung.leaked_terms_by_query_id[query_id])
                print(
                    f"  S4 {query_class.value}: {flagged} of {len(used)} queries hold an "
                    "attack-only token"
                )
    print(f"written: {arguments.output}")
    return 0


def _single_field_summary(rung: RungShortcutCheck, check: SingleFieldCheck) -> str:
    probe = check.probe
    contaminated = ", ".join(
        f"{field_name} {probe.accuracy_by_field_name[field_name]:.3f}"
        for field_name in check.contaminated_field_names
    )
    return (
        f"rung {rung.rung_size}: S3 contaminated: {contaminated or 'none'} "
        f"(no field {probe.no_field_accuracy:.3f} on the latest {probe.judged_event_count} events)"
    )


@dataclass(frozen=True, slots=True)
class _FloorFlag:
    """One validate flag: the ClassFloor field it lowers, and how its value is read."""

    argument: str
    floor_field: str
    parse: type[int] | type[float]


_FLOOR_FLAGS = (
    _FloorFlag("minimum_cases_per_class", "minimum_cases", int),
    _FloorFlag("minimum_null_cases_per_class", "minimum_null_cases", int),
    _FloorFlag(
        "minimum_answerable_malicious_cases_per_class", "minimum_answerable_malicious_cases", int
    ),
    _FloorFlag("null_case_share_target", "null_case_share_target", float),
)


@dataclass(slots=True)
class _FloorDraft:
    """A floor while the flags are being read; frozen into a ClassFloor once they all are."""

    minimum_cases: int
    minimum_null_cases: int
    minimum_answerable_malicious_cases: int
    null_case_share_target: float

    @classmethod
    def of(cls, floor: ClassFloor) -> _FloorDraft:
        return cls(
            floor.minimum_cases,
            floor.minimum_null_cases,
            floor.minimum_answerable_malicious_cases,
            floor.null_case_share_target,
        )

    def lower(self, floor_field: str, value: int | float) -> None:
        setattr(self, floor_field, value)

    def frozen(self) -> ClassFloor:
        return ClassFloor(
            minimum_cases=self.minimum_cases,
            minimum_null_cases=self.minimum_null_cases,
            minimum_answerable_malicious_cases=self.minimum_answerable_malicious_cases,
            null_case_share_target=self.null_case_share_target,
        )


def _targets(composition: Composition, arguments: argparse.Namespace) -> GroundTruthTargets:
    """Bare values lower the floor every class shares; CLASS=N values then lower one class's."""
    protocol_targets = GroundTruthTargets.from_protocol(composition.protocol)
    shared = _FloorDraft.of(protocol_targets.floor_for(QueryClass.POINT_LOOKUP))
    per_class: list[tuple[QueryClass, str, int | float]] = []
    for flag in _FLOOR_FLAGS:
        for text in getattr(arguments, flag.argument) or ():
            class_name, _, value_text = text.rpartition("=")
            value = _floor_value(flag, text, value_text)
            if class_name:
                per_class.append((_query_class_named(class_name, text), flag.floor_field, value))
            else:
                shared.lower(flag.floor_field, value)
    drafts: dict[QueryClass, _FloorDraft] = {}
    for query_class, floor_field, value in per_class:
        drafts.setdefault(query_class, _FloorDraft.of(shared.frozen())).lower(floor_field, value)
    return replace(
        protocol_targets,
        minimum_cases_per_class=shared.minimum_cases,
        minimum_null_cases_per_class=shared.minimum_null_cases,
        minimum_answerable_malicious_cases_per_class=shared.minimum_answerable_malicious_cases,
        null_case_share_target=shared.null_case_share_target,
        class_floors={query_class: draft.frozen() for query_class, draft in drafts.items()},
    )


def _floor_value(flag: _FloorFlag, text: str, value_text: str) -> int | float:
    try:
        return flag.parse(value_text)
    except ValueError as malformed:
        raise InvalidConfigurationError(
            f"--{flag.argument.replace('_', '-')} takes N or CLASS=N, got {text!r}"
        ) from malformed


def _query_class_named(class_name: str, text: str) -> QueryClass:
    try:
        return QueryClass(class_name)
    except ValueError as unknown:
        raise InvalidConfigurationError(
            f"{text!r} names no query class; the classes are "
            f"{[member.value for member in QueryClass]}"
        ) from unknown


def _split(composition: Composition, arguments: argparse.Namespace) -> int:
    queries = read_query_file(arguments.queries)
    targets = GroundTruthTargets.from_protocol(composition.protocol)
    split = draw_query_split(queries, targets.tuning_split_seed, targets.tuning_split_share)
    write_query_split(arguments.output, split, queries, composition.protocol.version)

    clusters: dict[tuple[str, str], dict[SplitRole, set[str]]] = defaultdict(
        lambda: {SplitRole.TUNING: set(), SplitRole.REPORTING: set()}
    )
    for query in queries:
        clusters[(query.corpus_id, query.query_class.value)][split.role_of(query)].add(
            query.cluster_id
        )
    for (corpus_id, class_name), by_role in sorted(clusters.items()):
        print(
            f"{corpus_id} {class_name}: {len(by_role[SplitRole.TUNING])} tuning clusters, "
            f"{len(by_role[SplitRole.REPORTING])} reporting clusters"
        )
    print(f"split written to {arguments.output}; it is drawn once and never redrawn")
    return 0
