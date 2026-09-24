"""The Phase 4 tables, from what reported runs recorded (protocol 4.8).

Cells come from any number of runs, because a corpus's rungs are swept by more than one plan, but
one arm is measured once per cell: two measurements of one arm in one cell would hand the
multiplicity correction an arm compared against itself, and nothing here picks between them.

Runs meet in one cell only if they held the same settings constant (`require_poolable_runs`):
arms measured on another box, lockfile or protocol would be paired as if they were not. Runs that
cover disjoint cells may differ, since no cell compares an arm of one with an arm of the other.

Every cell also carries S3 and S4 of the shortcut check, taken on the ground truth by `gold
shortcuts` rather than by any run, and refused if it was taken under another protocol or for
another corpus: the tables report every cell with and without S4's flagged cases, and a check that
does not describe these runs would set aside the wrong ones.
"""

from __future__ import annotations

from collections.abc import Sequence

from bakeoff.application.ground_truth_validation import GroundTruthTargets
from bakeoff.application.retrieval_sweep import SELECTION_METRIC_PATH
from bakeoff.domain.decision_tables import (
    SHORTCUT_CHECK_METRIC_NAME,
    ArmInCell,
    CellEvidence,
    CellReport,
    RecordedArm,
    RecordedCell,
    ShortcutCheckSettings,
    report_cell,
    require_poolable_runs,
)
from bakeoff.domain.errors import ConfigHashMismatchError, InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.shortcut_check import GroundTruthShortcutCheck
from bakeoff.domain.significance import SignificanceSettings

type _CellKey = tuple[str, QueryClass, int]


def build_cell_reports(
    recorded_cells: Sequence[RecordedCell],
    queries: Sequence[EvaluationQuery],
    protocol: ProtocolConstants,
    shortcut_check: GroundTruthShortcutCheck,
) -> tuple[CellReport, ...]:
    """One report per corpus x class x rung, in class order and then rung order."""
    _require_check_of_these_runs(recorded_cells, shortcut_check)
    settings = SignificanceSettings.from_protocol(protocol)
    shortcut_check_settings = ShortcutCheckSettings.from_protocol(protocol)
    targets = GroundTruthTargets.from_protocol(protocol)
    metric_by_class = protocol.require_mapping(SELECTION_METRIC_PATH)
    cluster_id_by_query_id = {query.query_id: query.cluster_id for query in queries}
    class_order = {query_class: position for position, query_class in enumerate(QueryClass)}

    reports: list[CellReport] = []
    arms_by_cell = _arms_by_cell(recorded_cells)
    for key in sorted(arms_by_cell, key=lambda key: (key[0], class_order[key[1]], key[2])):
        corpus_id, query_class, rung_size = key
        metric_name = metric_by_class.get(query_class.value)
        if not isinstance(metric_name, str):
            raise InvalidConfigurationError(
                f"{SELECTION_METRIC_PATH} names no metric for {query_class.value}"
            )
        evidence = CellEvidence(
            corpus_id=corpus_id,
            query_class=query_class,
            rung_size=rung_size,
            metric_name=metric_name,
            arms=tuple(_on_metric(arm, metric_name, key) for arm in arms_by_cell[key]),
            cluster_id_by_query_id=cluster_id_by_query_id,
            independent_seed_count=len(
                {
                    query.cluster_id
                    for query in queries
                    if query.corpus_id == corpus_id
                    and query.query_class is query_class
                    and query.minimum_rung <= rung_size
                }
            ),
            minimum_seed_count=targets.minimum_cases_per_class,
            rung_shortcut_check=shortcut_check.at_rung(rung_size),
        )
        reports.append(report_cell(evidence, settings, shortcut_check_settings))
    return tuple(reports)


def _require_check_of_these_runs(
    recorded_cells: Sequence[RecordedCell], shortcut_check: GroundTruthShortcutCheck
) -> None:
    for cell in recorded_cells:
        if cell.corpus_id != shortcut_check.corpus_id:
            raise InvalidConfigurationError(
                f"{cell.cell_id} is a cell of {cell.corpus_id}, and the shortcut check was taken "
                f"on {shortcut_check.corpus_id}"
            )
        if cell.manifest.protocol_version != shortcut_check.protocol_version:
            raise ConfigHashMismatchError(
                f"{cell.cell_id} was measured under protocol {cell.manifest.protocol_version}, "
                f"and the shortcut check was taken under {shortcut_check.protocol_version}; take "
                "it again with `gold shortcuts` under the runs' protocol"
            )


def _arms_by_cell(recorded_cells: Sequence[RecordedCell]) -> dict[_CellKey, list[RecordedArm]]:
    arms_by_cell: dict[_CellKey, list[RecordedArm]] = {}
    manifest_by_cell: dict[_CellKey, RunManifest] = {}
    for cell in recorded_cells:
        key = (cell.corpus_id, cell.query_class, cell.rung_size)
        require_poolable_runs(
            cell.cell_id, manifest_by_cell.setdefault(key, cell.manifest), cell.manifest
        )
        arms = arms_by_cell.setdefault(key, [])
        for arm in cell.arms:
            if any(recorded.arm_id == arm.arm_id for recorded in arms):
                raise InvalidConfigurationError(
                    f"{arm.arm_id} was measured twice in {cell.cell_id}; pass one run per cell"
                )
            arms.append(arm)
    return arms_by_cell


def _on_metric(arm: RecordedArm, metric_name: str, key: _CellKey) -> ArmInCell:
    if (
        metric_name not in arm.mean_by_metric_name
        or metric_name not in arm.value_by_query_id_by_metric_name
    ):
        raise InvalidConfigurationError(
            f"{arm.arm_id} in {_cell_id(key)} recorded no {metric_name}, the class's primary metric"
        )
    if SHORTCUT_CHECK_METRIC_NAME not in arm.mean_by_metric_name:
        raise InvalidConfigurationError(
            f"{arm.arm_id} in {_cell_id(key)} recorded no {SHORTCUT_CHECK_METRIC_NAME}, which the "
            "shortcut check compares on"
        )
    return ArmInCell(
        arm_id=arm.arm_id,
        primary_metric_mean_over_queries=arm.mean_by_metric_name[metric_name],
        recall_at_10_mean=arm.mean_by_metric_name[SHORTCUT_CHECK_METRIC_NAME],
        p95_latency_ms=arm.p95_latency_ms,
        index_build_seconds=arm.index_build_seconds,
        value_by_query_id=arm.value_by_query_id_by_metric_name[metric_name],
    )


def _cell_id(key: _CellKey) -> str:
    corpus_id, query_class, rung_size = key
    return f"{corpus_id}/{query_class.value}/{rung_size}"
