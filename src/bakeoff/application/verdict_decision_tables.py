"""The mode-E decision tables, from what verdict runs recorded (protocol 4.6, 4.8).

A cell's arms usually come from more than one run: the mode-R arms are put to the generator from
their own plans with the selection those sweeps closed, and A0, A5 and A6 from the mode-E plans,
which need none. They meet in one cell under the same rules as mode R: one measurement of an arm
per cell, and only runs that held the same settings constant (`require_poolable_runs`).
"""

from __future__ import annotations

from collections.abc import Sequence

from bakeoff.application.ground_truth_validation import GroundTruthTargets
from bakeoff.domain.decision_tables import require_poolable_runs
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.significance import SignificanceSettings
from bakeoff.domain.verdict_decision_tables import (
    PRIMARY_RANKING_METRIC_NAME,
    RecordedVerdictArm,
    RecordedVerdictCell,
    VerdictCellEvidence,
    VerdictCellReport,
    report_verdict_cell,
)

PRIMARY_RANKING_METRIC_PATH = "metrics.primary_ranking_metric"

type _CellKey = tuple[str, QueryClass, int]


def build_verdict_cell_reports(
    recorded_cells: Sequence[RecordedVerdictCell],
    queries: Sequence[EvaluationQuery],
    protocol: ProtocolConstants,
) -> tuple[VerdictCellReport, ...]:
    """One report per corpus x class x rung, in class order and then rung order.

    Refuses a protocol that ranks verdicts on another column than the one these tables decide on:
    the protocol may freeze a different metric tomorrow, and must never freeze one and be ranked
    by another.
    """
    ranked_on = protocol.require_text(PRIMARY_RANKING_METRIC_PATH)
    if ranked_on != PRIMARY_RANKING_METRIC_NAME:
        raise InvalidConfigurationError(
            f"{PRIMARY_RANKING_METRIC_PATH} is frozen at {ranked_on}; the verdict tables rank on "
            f"{PRIMARY_RANKING_METRIC_NAME}"
        )
    settings = SignificanceSettings.from_protocol(protocol)
    targets = GroundTruthTargets.from_protocol(protocol)
    cluster_id_by_query_id = {query.query_id: query.cluster_id for query in queries}
    class_order = {query_class: position for position, query_class in enumerate(QueryClass)}

    arms_by_cell = _arms_by_cell(recorded_cells)
    return tuple(
        report_verdict_cell(
            VerdictCellEvidence(
                corpus_id=key[0],
                query_class=key[1],
                rung_size=key[2],
                arms=tuple(arms_by_cell[key]),
                cluster_id_by_query_id=cluster_id_by_query_id,
                minimum_attack_seed_count=targets.minimum_answerable_malicious_cases_per_class,
            ),
            settings,
        )
        for key in sorted(arms_by_cell, key=lambda key: (key[0], class_order[key[1]], key[2]))
    )


def _arms_by_cell(
    recorded_cells: Sequence[RecordedVerdictCell],
) -> dict[_CellKey, list[RecordedVerdictArm]]:
    arms_by_cell: dict[_CellKey, list[RecordedVerdictArm]] = {}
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
