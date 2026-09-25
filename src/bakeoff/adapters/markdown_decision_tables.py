"""The Phase 4 tables as Markdown: the decision table first, then one table per cell (protocol 4.8).

A reader who stops after the decision table should still see which cells cannot carry a claim, so
the underpowered and shortcut marks sit on the decision table itself, not only in the cell tables.
The mode-E tables (`markdown_verdict_tables`) lay out their decision table, state a decision and
print an MDD with the public functions here, so the two read alike.

The shortcut checks on the ground truth, S3 and S4, follow it once for every rung, and each cell
repeats its own: S4's flagged cases are kept in every table, with each arm beside them without.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from bakeoff.domain.cell_decisions import ArmComparison, CellDecision, TieBreak
from bakeoff.domain.decision_tables import (
    FLAGGED_QUERIES_ARE_DELETED_PATH,
    SHORTCUT_CHECK_METRIC_NAME,
    ArmInCell,
    AttackOnlyTokenStratum,
    CellReport,
    ShortcutCheck,
)
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.session_features import C1_SETTINGS_PATH
from bakeoff.domain.shortcut_check import SINGLE_FIELD_ACCURACY_PATH, SingleFieldCheck
from bakeoff.domain.significance import SignificanceSettings

UNDERPOWERED_MARK = "†"
SHORTCUT_MARK = "‡"
LISTED_TERM_COUNT = 8
"""How many of a cell's leaked terms its section names, commonest first; the rest are counted."""


def render_decision_tables(
    reports: Sequence[CellReport],
    run_names: Sequence[str],
    settings: SignificanceSettings,
    excluded_query_ids: Sequence[str] = (),
) -> str:
    exclusion = (
        [
            "",
            "Left out of every cell: "
            f"{', '.join(f'`{query_id}`' for query_id in excluded_query_ids)}. Their values are "
            "dropped and every mean and test is taken over the queries left; p95 latency and "
            "build time are as measured, with them.",
        ]
        if excluded_query_ids
        else []
    )
    lines = [
        "# Mode-R decision tables",
        "",
        f"Runs: {', '.join(f'`{name}`' for name in run_names)}. Each arm's configuration was "
        "selected on the tuning split and is measured here on the reporting split.",
        *exclusion,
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
        "Means count each seed once, as the paired tests do, so the leader is the arm with the "
        "highest seed mean and every Δ is the difference of two seed means in its table. The mean "
        "over queries, as the results table holds it, is shown beside it.",
        "",
        *_decision_table(reports),
        *_ground_truth_checks(reports),
    ]
    for report in reports:
        lines += ["", *_cell_section(report, settings)]
    return "\n".join(lines) + "\n"


def render_decision_grid(text_by_cell: Mapping[tuple[str, QueryClass, int], str]) -> list[str]:
    """One table per corpus, keyed by (corpus, class, rung): a row per class in class order and a
    column per rung any cell was measured at, so a class missing at a rung reads "not measured"."""
    rung_sizes = sorted({rung_size for _, _, rung_size in text_by_cell})
    corpus_ids = sorted({corpus_id for corpus_id, _, _ in text_by_cell})
    lines: list[str] = []
    for corpus_id in corpus_ids:
        if len(corpus_ids) > 1:
            lines += [f"### {corpus_id}", ""]
        lines += [
            "| Class | " + " | ".join(f"{rung:,}" for rung in rung_sizes) + " |",
            "|---|" + "---|" * len(rung_sizes),
        ]
        for query_class in QueryClass:
            by_rung = {
                rung_size: text
                for (cell_corpus_id, cell_class, rung_size), text in text_by_cell.items()
                if cell_corpus_id == corpus_id and cell_class is query_class
            }
            if not by_rung:
                continue
            cells = [by_rung.get(rung, "not measured") for rung in rung_sizes]
            lines.append(f"| {query_class.value} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def describe_decision(decision: CellDecision) -> str:
    """The winner in bold, or the tied set in the order its tie-break put it, and why."""
    if decision.winning_arm_id is not None:
        return f"**{decision.winning_arm_id}**"
    reason = _tie_break_reason(decision.tie_break)
    return f"tied: {', '.join(decision.tied_arm_ids)}" + (f" ({reason})" if reason else "")


def format_minimum_detectable_difference(difference: float | None, seed_count: int) -> str:
    """Never 0.000: an MDD with no spread behind it is not estimable, and one that rounds to zero
    at three places is still larger than zero."""
    if difference is None:
        return f"not estimable (no spread across {seed_count} seeds)"
    printed = f"{difference:.3f}"
    return "< 0.001" if printed == "0.000" else printed


def _decision_table(reports: Sequence[CellReport]) -> list[str]:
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
        f"{UNDERPOWERED_MARK} underpowered: the class has fewer independent seeds at this rung "
        "than the protocol's floor; the cell section gives its MDD. "
        f"{SHORTCUT_MARK} shortcut-solvable: a C3 shortcut reaches its protocol flag ratio of the "
        f"best retrieval arm's `{SHORTCUT_CHECK_METRIC_NAME}` (protocol 4.3, S1 and S2); the cell "
        "section names the shortcut and the ratio.",
    ]


def _ground_truth_checks(reports: Sequence[CellReport]) -> list[str]:
    """S3 and S4 for every rung at once, taken on the ground truth rather than by any run."""
    if not reports:
        return []
    single_field = reports[0].single_field_check
    train_share = single_field.probe.train_share
    lines = [
        "",
        "## Shortcut checks on the ground truth",
        "",
        "**S3, single-field classifier (protocol 4.3).** Each normalised field alone predicts "
        "whether an event is an attack: every value answers the label it carried most often in "
        f"the earliest {train_share:.0%} of the rung's events (the split of "
        f"`{C1_SETTINGS_PATH}`), and a value never seen there answers the commoner label, as the "
        "no-field row does for every event. Accuracy is over the latest "
        f"{1 - train_share:.0%}. **Bold**: contaminated, above `{SINGLE_FIELD_ACCURACY_PATH}` = "
        f"{single_field.accuracy_flag:g} and above the no-field row.",
        "",
        "**S4, attack-only tokens (protocol 4.3).** A reporting case is flagged when its text "
        "holds a term that an attack-labelled event of the rung holds and no benign event does, "
        "with events rendered and cut as the protocol renders and tokenises them for the lexical "
        f"arms. Flagged cases stay in every table (`{FLAGGED_QUERIES_ARE_DELETED_PATH}`); each "
        "cell section names the terms and gives every arm without them.",
    ]
    corpus_ids = sorted({report.evidence.corpus_id for report in reports})
    for corpus_id in corpus_ids:
        of_corpus = [report for report in reports if report.evidence.corpus_id == corpus_id]
        lines += [""] + ([f"### {corpus_id}", ""] if len(corpus_ids) > 1 else [])
        lines += [*_single_field_table(of_corpus), "", *_attack_only_token_table(of_corpus)]
    return lines


def _single_field_table(reports: Sequence[CellReport]) -> list[str]:
    check_by_rung = {report.evidence.rung_size: report.single_field_check for report in reports}
    rung_sizes = sorted(check_by_rung)
    field_names = tuple(check_by_rung[rung_sizes[0]].probe.accuracy_by_field_name)
    lines = [
        "| S3 field | " + " | ".join(f"{rung:,}" for rung in rung_sizes) + " |",
        "|---|" + "---|" * len(rung_sizes),
        "| no field | "
        + " | ".join(f"{check_by_rung[rung].probe.no_field_accuracy:.3f}" for rung in rung_sizes)
        + " |",
    ]
    for field_name in field_names:
        cells = [_field_accuracy(check_by_rung[rung], field_name) for rung in rung_sizes]
        lines.append(f"| {field_name} | " + " | ".join(cells) + " |")
    return lines


def _field_accuracy(check: SingleFieldCheck, field_name: str) -> str:
    accuracy = check.probe.accuracy_by_field_name.get(field_name)
    if accuracy is None:
        return "not probed"
    printed = f"{accuracy:.3f}"
    return f"**{printed}**" if field_name in check.contaminated_field_names else printed


def _attack_only_token_table(reports: Sequence[CellReport]) -> list[str]:
    rung_sizes = sorted({report.evidence.rung_size for report in reports})
    lines = [
        "| S4 flagged reporting cases | " + " | ".join(f"{rung:,}" for rung in rung_sizes) + " |",
        "|---|" + "---|" * len(rung_sizes),
    ]
    for query_class in QueryClass:
        by_rung = {
            report.evidence.rung_size: report
            for report in reports
            if report.evidence.query_class is query_class
        }
        if not by_rung:
            continue
        cells = [
            f"{by_rung[rung].attack_only_token_stratum.flagged_case_count} of "
            f"{by_rung[rung].reporting_case_count}"
            if rung in by_rung
            else "not measured"
            for rung in rung_sizes
        ]
        lines.append(f"| {query_class.value} | " + " | ".join(cells) + " |")
    return lines


def _decision_cell(report: CellReport) -> str:
    marks = (UNDERPOWERED_MARK if report.is_underpowered else "") + (
        SHORTCUT_MARK if report.is_shortcut_solvable else ""
    )
    return describe_decision(report.decision) + (f" {marks}" if marks else "")


def _tie_break_reason(tie_break: TieBreak) -> str:
    return {
        TieBreak.TOKENS_PER_CASE: "by tokens per case",
        TieBreak.P95_LATENCY: "by p95 latency",
        TieBreak.UNBROKEN: "unbroken",
        TieBreak.NOT_TIED: "",
    }[tie_break]


def _cell_section(report: CellReport, settings: SignificanceSettings) -> list[str]:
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
        f"Decision: {_decision_cell(report)}. MDD for {report.leader_arm_id} against "
        f"{report.runner_up_arm_id}: {_minimum_detectable_difference(report)}.",
    ]
    if report.is_underpowered:
        lines += ["", _underpowered_statement(report)]
    if report.shortcut_checks:
        lines += ["", _shortcut_check_statement(report.shortcut_checks)]
    for check in report.shortcut_checks:
        if check.flags_the_class:
            lines += ["", _shortcut_solvable_statement(check)]
    lines += [
        "",
        _single_field_statement(report.single_field_check),
        "",
        _attack_only_token_statement(report),
        "",
        f"| Arm | {metric} (per seed) | {metric} (per query) | {metric} without S4 (per seed) | "
        f"Δ vs leader [{_confidence_level(settings)} CI] | Oracle gap | p95 latency (ms) | "
        "Build (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    arms = sorted(
        evidence.arms,
        key=lambda arm: (
            arm.is_control,
            -report.mean_over_seeds_by_arm_id[arm.arm_id],
            arm.arm_id,
        ),
    )
    for arm in arms:
        lines.append(_arm_row(report, arm))
    lines += [
        "",
        "`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).",
    ]
    return lines


def _minimum_detectable_difference(report: CellReport) -> str:
    return format_minimum_detectable_difference(
        report.minimum_detectable_difference, report.reporting_seed_count
    )


def _underpowered_statement(report: CellReport) -> str:
    if report.minimum_detectable_difference is None:
        return (
            "**Underpowered: minimum detectable difference "
            f"{_minimum_detectable_difference(report)}.** The two leading arms differ by the same "
            "amount on every seed, so this cell cannot say how large a difference it would miss."
        )
    printed = _minimum_detectable_difference(report)
    relation = printed if printed.startswith("<") else f"= {printed}"
    return (
        f"**Underpowered: minimum detectable difference {relation}.** A true difference smaller "
        "than this between the two leading arms would usually be reported as a tie."
    )


def _shortcut_check_statement(checks: Sequence[ShortcutCheck]) -> str:
    first = checks[0]
    measured = "; ".join(
        f"{check.shortcut_arm_id} {check.shortcut_recall_at_10:.3f} (flags at "
        f"{check.flag_threshold:.3f}, `{check.rule.protocol_path}` = {check.rule.flag_ratio:g})"
        for check in checks
    )
    return (
        f"Shortcut check (protocol 4.3) on `{SHORTCUT_CHECK_METRIC_NAME}`, against the best "
        f"retrieval arm {first.best_arm_id} at {first.best_arm_recall_at_10:.3f}: {measured}."
    )


def _shortcut_solvable_statement(check: ShortcutCheck) -> str:
    return (
        f"**Shortcut-solvable: {check.shortcut_arm_id} reaches {SHORTCUT_CHECK_METRIC_NAME} "
        f"{check.shortcut_recall_at_10:.3f}, at least {check.rule.flag_ratio:.0%} of "
        f"{check.best_arm_id}'s {check.best_arm_recall_at_10:.3f} "
        f"(`{check.rule.protocol_path}` = {check.rule.flag_ratio:g}).** The class can be "
        "answered here without retrieval."
    )


def _single_field_statement(check: SingleFieldCheck) -> str:
    contaminated = check.contaminated_field_names
    if not contaminated:
        return "S3: no field is contaminated at this rung."
    accuracies = ", ".join(
        f"{field_name} {check.probe.accuracy_by_field_name[field_name]:.3f}"
        for field_name in contaminated
    )
    return (
        f"S3: contaminated at this rung: {accuracies}, against "
        f"{check.probe.no_field_accuracy:.3f} with no field "
        f"(`{SINGLE_FIELD_ACCURACY_PATH}` = {check.accuracy_flag:g})."
    )


def _attack_only_token_statement(report: CellReport) -> str:
    stratum = report.attack_only_token_stratum
    if not stratum.flagged_case_count:
        return "S4: no reporting case holds an attack-only token."
    flagged = (
        f"S4: {stratum.flagged_case_count} of {report.reporting_case_count} reporting cases hold "
        f"an attack-only token ({_leaked_term_counts(stratum)})."
    )
    if stratum.unflagged_leader_arm_id is None:
        return f"{flagged} None is left to report without them."
    return (
        f"{flagged} Without them: {stratum.unflagged_case_count} cases from "
        f"{stratum.unflagged_seed_count} seeds, led by {stratum.unflagged_leader_arm_id}."
    )


def _leaked_term_counts(stratum: AttackOnlyTokenStratum) -> str:
    """Each term with the number of flagged cases holding it, so `and` in sixty cases reads
    differently from an attacker's address in two."""
    counts = Counter(term for terms in stratum.flagged_terms_by_query_id.values() for term in terms)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    listed = ", ".join(f"`{term}` in {count}" for term, count in ranked[:LISTED_TERM_COUNT])
    unlisted = len(ranked) - LISTED_TERM_COUNT
    if unlisted <= 0:
        return listed
    return f"{listed}, and {unlisted} more {'term' if unlisted == 1 else 'terms'}"


def _confidence_level(settings: SignificanceSettings) -> str:
    """The interval's level from the protocol's alpha: 0.05 prints 95%, 0.025 prints 97.5%."""
    return f"{(1.0 - settings.alpha) * 100:g}%"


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
    without = report.attack_only_token_stratum.unflagged_mean_over_seeds_by_arm_id.get(arm.arm_id)
    return (
        f"| {name} | {report.mean_over_seeds_by_arm_id[arm.arm_id]:.3f} | "
        f"{arm.primary_metric_mean_over_queries:.3f} | "
        f"{'—' if without is None else f'{without:.3f}'} | {against_leader} | "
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
