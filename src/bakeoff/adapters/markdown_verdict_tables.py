"""The mode-E tables as Markdown: the decision table first, then one table per cell (protocol 4.8).

Every difference is printed in false-negative rate, where lower is better, although the cell is
decided on attacks escalated (`verdict_decision_tables`): the protocol ranks on false negatives,
and a table printing the complement would leave the reader to turn every number round.
The layout, the marks and the wording of a decision are mode R's (`markdown_decision_tables`), so
the two tables read alike.
"""

from __future__ import annotations

from collections.abc import Sequence

from bakeoff.adapters.markdown_decision_tables import (
    UNDERPOWERED_MARK,
    describe_decision,
    format_minimum_detectable_difference,
    render_decision_grid,
)
from bakeoff.domain.significance import SignificanceSettings
from bakeoff.domain.verdict_decision_tables import RecordedVerdictArm, VerdictCellReport


def render_verdict_decision_tables(
    reports: Sequence[VerdictCellReport], run_names: Sequence[str], settings: SignificanceSettings
) -> str:
    lines = [
        "# Mode-E decision tables",
        "",
        f"Runs: {', '.join(f'`{name}`' for name in run_names)}. Each arm's verdicts come from the "
        "configuration its mode-R selection closed on, or, for an arm with no ranked list (A0, "
        "A5, A6), the one configuration its plan offers; each cell section names the generator "
        "and prompt its arms were put to.",
        "",
        "**Every difference below is in false-negative rate (FN rate), and lower is better.** An "
        "attack case is a false negative when its verdict did not come back malicious: an attack "
        "answered benign, abstained on or met with an unreadable reply was not escalated "
        "(protocol 4.8, `metrics.primary_ranking_metric`).",
        "",
        "Within each cell, arms are compared pairwise on each attack case's false-negative "
        "outcome, counting seeds rather than paraphrases: exact McNemar, Holm-Bonferroni across "
        f"the cell's arms, alpha = {settings.alpha} (protocol 4.6). An arm wins only by beating "
        "every other arm; otherwise the cell lists the tied set, ordered by tokens per case and "
        "then p95 latency. Controls (C0 oracle, C1 classical detector, C2 rules floor, C3 "
        "shortcuts) are shown beside the arms and never "
        "compete. The minimum detectable difference (MDD) is in FN rate, for the leader against "
        f"the runner-up, at {settings.minimum_detectable_difference_power:.0%} power "
        "(protocol 4.4).",
        "",
        "FN rates count each attack seed once, as the paired test does, so the leader is the arm "
        "with the lowest seed FN rate, and Δ is the arm's seed FN rate minus the leader's: "
        "positive is attacks the leader escalated and the arm let through. The oracle gap is the "
        "arm's seed FN rate minus C0's, the generator's own when shown exactly the gold events. "
        "The FN rate over cases, as the verdict table holds it, is shown beside it, and so are the "
        "table's other rates: missed as benign over attacks (the misses answered benign rather "
        "than abstained on), FP rate over the cases that are not attacks, unreadable replies and "
        "gated correctness over every case. Tokens per case (input plus output) and p95 latency "
        "are the verdict generation's alone: retrieval is not in them, so neither are the model "
        "calls an agent arm (A5, A6) makes while it searches.",
        "",
        *_decision_table(reports),
    ]
    for report in reports:
        lines += ["", *_cell_section(report)]
    return "\n".join(lines) + "\n"


def _decision_table(reports: Sequence[VerdictCellReport]) -> list[str]:
    return [
        "## Decision table",
        "",
        *render_decision_grid(
            {
                (
                    report.evidence.corpus_id,
                    report.evidence.query_class,
                    report.evidence.rung_size,
                ): _decision_cell(report)
                for report in reports
            }
        ),
        f"{UNDERPOWERED_MARK} underpowered: fewer independent attack seeds were put to the "
        "generator in this cell than the protocol's floor for answerable malicious cases "
        "(`ground_truth.answerable_malicious_cases_minimum`); the cell section gives its MDD.",
    ]


def _decision_cell(report: VerdictCellReport) -> str:
    mark = f" {UNDERPOWERED_MARK}" if report.is_underpowered else ""
    return describe_decision(report.decision) + mark


def _cell_section(report: VerdictCellReport) -> list[str]:
    evidence = report.evidence
    lines = [
        f"## {evidence.corpus_id} · {evidence.query_class.value} · {evidence.rung_size:,}",
        "",
        f"Generator `{report.generator_model_version}`, prompt `{report.prompt_template_id}`. "
        f"{report.case_count} cases answered, {report.attack_case_count} of them attacks from "
        f"{report.attack_seed_count} independent seeds; the protocol's floor is "
        f"{evidence.minimum_attack_seed_count} attack seeds.",
        "",
        f"Decision: {_decision_cell(report)}. MDD for {report.leader_arm_id} against "
        f"{report.runner_up_arm_id}: {_minimum_detectable_difference(report)}.",
    ]
    if report.is_underpowered:
        lines += ["", _underpowered_statement(report)]
    lines += [
        "",
        "| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | "
        "Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | "
        "p95 latency (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    arms = sorted(
        evidence.arms,
        key=lambda arm: (
            arm.is_control,
            report.false_negative_rate_over_seeds_by_arm_id[arm.arm_id],
            arm.arm_id,
        ),
    )
    lines += [_arm_row(report, arm) for arm in arms]
    lines += [
        "",
        "`*` significant after Holm-Bonferroni within the cell. FN rate, Δ and oracle gap: lower "
        "is better. Controls are marked (control).",
    ]
    return lines


def _minimum_detectable_difference(report: VerdictCellReport) -> str:
    return format_minimum_detectable_difference(
        report.minimum_detectable_difference, report.attack_seed_count
    )


def _underpowered_statement(report: VerdictCellReport) -> str:
    printed = _minimum_detectable_difference(report)
    if report.minimum_detectable_difference is None:
        return (
            f"**Underpowered: minimum detectable difference {printed}.** The two leading arms "
            "differ by the same amount on every attack seed, so this cell cannot say how large a "
            "difference it would miss."
        )
    relation = printed if printed.startswith("<") else f"= {printed}"
    return (
        f"**Underpowered: minimum detectable difference {relation}.** A true difference in FN "
        "rate smaller than this between the two leading arms would usually be reported as a tie."
    )


def _arm_row(report: VerdictCellReport, arm: RecordedVerdictArm) -> str:
    name = f"{arm.arm_id} (control)" if arm.is_control else arm.arm_id
    if arm.is_control:
        against_leader = "—"
    elif arm.arm_id == report.leader_arm_id:
        against_leader = "leader"
    else:
        difference = report.difference_from_leader(arm.arm_id)
        mark = " *" if difference.is_significant else ""
        against_leader = f"{difference.false_negative_rate_difference:+.3f}{mark}"
    gap = report.oracle_gap_by_arm_id.get(arm.arm_id)
    return (
        f"| {name} | {report.false_negative_rate_over_seeds_by_arm_id[arm.arm_id]:.3f} | "
        f"{arm.false_negative_rate:.3f} | {against_leader} | "
        f"{'—' if gap is None else f'{gap:+.3f}'} | {arm.missed_as_benign_rate:.3f} | "
        f"{arm.false_positive_rate:.3f} | {arm.unreadable_reply_rate:.3f} | "
        f"{arm.gated_correctness:.3f} | {arm.tokens_per_case:,.0f} | {arm.p95_latency_ms:,.0f} |"
    )
