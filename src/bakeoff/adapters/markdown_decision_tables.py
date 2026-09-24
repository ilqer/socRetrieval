"""The Phase 4 tables as Markdown: the decision table first, then one table per cell (protocol 4.8).

A reader who stops after the decision table should still see which cells cannot carry a claim, so
the underpowered and shortcut marks sit on the decision table itself, not only in the cell tables.
"""

from __future__ import annotations

from collections.abc import Sequence

from bakeoff.domain.cell_decisions import ArmComparison, TieBreak
from bakeoff.domain.decision_tables import ArmInCell, CellReport
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.significance import SignificanceSettings

UNDERPOWERED_MARK = "†"
SHORTCUT_MARK = "‡"


def render_decision_tables(
    reports: Sequence[CellReport], run_names: Sequence[str], settings: SignificanceSettings
) -> str:
    lines = [
        "# Mode-R decision tables",
        "",
        f"Runs: {', '.join(f'`{name}`' for name in run_names)}. Each arm's configuration was "
        "selected on the tuning split and is measured here on the reporting split.",
        "",
        "Within each cell, arms are compared pairwise on the same queries, counting seeds rather "
        f"than paraphrases: a paired bootstrap ({settings.bootstrap_resamples:,} resamples, seed "
        f"{settings.bootstrap_seed}) for continuous metrics and exact McNemar for binary ones, "
        f"Holm-Bonferroni across the cell's arms, alpha = {settings.alpha}. An arm wins only by "
        "beating every other arm; otherwise the cell lists the tied set, ordered by p95 latency. "
        "Controls (C0 oracle, C3 shortcuts) are shown beside the arms and never compete. The "
        "minimum detectable difference (MDD) is for the leader against the runner-up, at "
        f"{settings.minimum_detectable_difference_power:.0%} power (protocol 4.4).",
        "",
        *_decision_table(reports),
    ]
    for report in reports:
        lines += ["", *_cell_section(report)]
    return "\n".join(lines) + "\n"


def _decision_table(reports: Sequence[CellReport]) -> list[str]:
    rung_sizes = sorted({report.evidence.rung_size for report in reports})
    corpus_ids = sorted({report.evidence.corpus_id for report in reports})
    lines = ["## Decision table", ""]
    for corpus_id in corpus_ids:
        if len(corpus_ids) > 1:
            lines += [f"### {corpus_id}", ""]
        lines += [
            "| Class | " + " | ".join(f"{rung:,}" for rung in rung_sizes) + " |",
            "|---|" + "---|" * len(rung_sizes),
        ]
        for query_class in QueryClass:
            by_rung = {
                report.evidence.rung_size: report
                for report in reports
                if report.evidence.corpus_id == corpus_id
                and report.evidence.query_class is query_class
            }
            if not by_rung:
                continue
            cells = [
                _decision_cell(by_rung[rung]) if rung in by_rung else "not measured"
                for rung in rung_sizes
            ]
            lines.append(f"| {query_class.value} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        f"{UNDERPOWERED_MARK} underpowered: the class has fewer independent seeds at this rung "
        "than the protocol's floor; the cell section gives its MDD. "
        f"{SHORTCUT_MARK} a shortcut baseline scores at least as high as the leading arm.",
    ]
    return lines


def _decision_cell(report: CellReport) -> str:
    decision = report.decision
    if decision.winning_arm_id is not None:
        text = f"**{decision.winning_arm_id}**"
    else:
        reason = _tie_break_reason(decision.tie_break)
        text = f"tied: {', '.join(decision.tied_arm_ids)}" + (f" ({reason})" if reason else "")
    marks = (UNDERPOWERED_MARK if report.is_underpowered else "") + (
        SHORTCUT_MARK if report.does_a_shortcut_reach_the_leader else ""
    )
    return text + (f" {marks}" if marks else "")


def _tie_break_reason(tie_break: TieBreak) -> str:
    return {
        TieBreak.TOKENS_PER_CASE: "by tokens per case",
        TieBreak.P95_LATENCY: "by p95 latency",
        TieBreak.UNBROKEN: "unbroken",
        TieBreak.NOT_TIED: "",
    }[tie_break]


def _cell_section(report: CellReport) -> list[str]:
    evidence = report.evidence
    metric = evidence.metric_name
    lines = [
        f"## {evidence.corpus_id} · {evidence.query_class.value} · {evidence.rung_size:,}",
        "",
        f"Primary metric `{metric}`. Reporting split: {report.reporting_case_count} answerable "
        f"cases from {report.reporting_seed_count} independent seeds. The class has "
        f"{evidence.independent_seed_count} seeds usable at this rung; the protocol's floor is "
        f"{evidence.minimum_seed_count}.",
        "",
        f"Decision: {_decision_cell(report)}. MDD {report.minimum_detectable_difference:.3f} "
        f"({report.leader_arm_id} against {report.runner_up_arm_id}).",
    ]
    if report.is_underpowered:
        lines += [
            "",
            f"**Underpowered: minimum detectable difference = "
            f"{report.minimum_detectable_difference:.3f}.** A true difference smaller than this "
            "between the two leading arms would usually be reported as a tie.",
        ]
    if report.does_a_shortcut_reach_the_leader:
        lines += [
            "",
            f"**Shortcut: {report.best_shortcut_arm_id} scores at least as high as "
            f"{report.leader_arm_id}.** The class is solvable here without retrieval.",
        ]
    lines += [
        "",
        f"| Arm | {metric} | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |",
        "|---|---|---|---|---|---|",
    ]
    arms = sorted(
        evidence.arms, key=lambda arm: (arm.is_control, -arm.primary_metric_mean, arm.arm_id)
    )
    for arm in arms:
        lines.append(_arm_row(report, arm))
    lines += [
        "",
        "`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).",
    ]
    return lines


def _arm_row(report: CellReport, arm: ArmInCell) -> str:
    name = f"{arm.arm_id} (control)" if arm.is_control else arm.arm_id
    if arm.is_control:
        against_leader = "—"
    elif arm.arm_id == report.leader_arm_id:
        against_leader = "leader"
    else:
        against_leader = _against_leader(
            _comparison(report.decision.comparisons, arm.arm_id, report.leader_arm_id)
        )
    gap = report.oracle_gap_by_arm_id.get(arm.arm_id)
    return (
        f"| {name} | {arm.primary_metric_mean:.3f} | {against_leader} | "
        f"{'—' if gap is None else f'{gap:.3f}'} | {arm.p95_latency_ms:,.0f} | "
        f"{arm.index_build_seconds:,.0f} |"
    )


def _comparison(
    comparisons: Sequence[ArmComparison], arm_id: str, against_arm_id: str
) -> ArmComparison:
    return next(
        comparison
        for comparison in comparisons
        if comparison.arm_id == arm_id and comparison.against_arm_id == against_arm_id
    )


def _against_leader(comparison: ArmComparison) -> str:
    interval = comparison.confidence_interval
    bounds = "" if interval is None else f" [{interval.lower:+.3f}, {interval.upper:+.3f}]"
    mark = " *" if comparison.is_significant else ""
    return f"{comparison.mean_difference:+.3f}{bounds}{mark}"
