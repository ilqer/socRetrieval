"""`bakeoff gold validate | split`: the ground truth is checked, and its split is drawn once.

`validate` exits 0 when every rule holds and 1 when any is violated, printing each violation
under the name of its rule, exactly as `corpus verify` does. It exits 2, through the shared
handler, when it cannot run at all.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from bakeoff.adapters.query_record import read_query_file
from bakeoff.adapters.query_split_file import read_query_split, write_query_split
from bakeoff.application.ground_truth_validation import (
    GroundTruthScope,
    GroundTruthTargets,
    validate_ground_truth,
)
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.query_split import SplitRole, draw_query_split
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
    gold = subcommands.add_parser("gold", help="validate the ground truth and draw its split")
    actions = gold.add_subparsers(dest="action", required=True)

    validate = actions.add_parser("validate", help="check every query against the stored rungs")
    add_shared_arguments(validate)
    add_store_arguments(validate)
    add_rung_arguments(validate)
    validate.add_argument("--split", type=Path, default=None, help="a split file to check too")
    # Lowering a count is the command line's place in the resolution order (ARCHITECTURE.md 7):
    # a fixture of ten queries cannot meet the protocol's 150 per class, and says so.
    validate.add_argument("--minimum-cases-per-class", type=int, default=None)
    validate.add_argument("--minimum-null-cases-per-class", type=int, default=None)
    validate.add_argument("--minimum-answerable-malicious-cases-per-class", type=int, default=None)
    validate.set_defaults(run=_validate)

    split = actions.add_parser("split", help="draw the tuning and reporting split, once")
    split.add_argument("--queries", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True, help="refused if it already exists")
    split.set_defaults(run=_split)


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


def _targets(composition: Composition, arguments: argparse.Namespace) -> GroundTruthTargets:
    protocol_targets = GroundTruthTargets.from_protocol(composition.protocol)
    overrides = {
        name: value
        for name, value in (
            ("minimum_cases_per_class", arguments.minimum_cases_per_class),
            ("minimum_null_cases_per_class", arguments.minimum_null_cases_per_class),
            (
                "minimum_answerable_malicious_cases_per_class",
                arguments.minimum_answerable_malicious_cases_per_class,
            ),
        )
        if value is not None
    }
    return replace(protocol_targets, **overrides)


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
