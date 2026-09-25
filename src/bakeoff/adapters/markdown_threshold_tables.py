"""The learned threshold as Markdown: one table per cell, one row per variant, each rate beside the
counts it is taken over, so a false-positive rate over six cases reads as the six cases it is."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from bakeoff.domain.verdict_threshold import MODEL_OWN_THRESHOLD, ThresholdCell, ThresholdRow

NOT_AVAILABLE = "n/a"


def render_threshold_tables(cells: Sequence[ThresholdCell], run_names: Sequence[str]) -> str:
    lines = [
        "# A threshold learned from the labels",
        "",
        f"Runs: {', '.join(f'`{name}`' for name in run_names)}. The model says malicious only "
        "when it holds malicious likelier than benign, a threshold of "
        f"{MODEL_OWN_THRESHOLD} on `malicious_probability`. Here that threshold is learned from "
        "labelled cases instead, and each variant is scored both ways.",
        "",
        "Each seed is judged by a threshold fitted on every other seed of the same row, its "
        "paraphrases held out with it, so no case is judged by a threshold that saw its label. "
        "The threshold maximises Youden's J (the share of attacks called malicious less the share "
        "of other cases called malicious); a case at or above it is called malicious. A case "
        "with no probability keeps the model's outcome; null cases are left out.",
        "",
        "FN rate is over attacks, where an abstention or unreadable reply counts as a miss; FP "
        "rate is over the cases that are not attacks. Threshold is the median of the fitted "
        "thresholds and their range. McNemar is exact and two-sided, the learned threshold "
        "against the model's own label, on every scored case; won and lost count the seeds the "
        "threshold got right more, or less, often. p-values are not corrected for the number of "
        "rows.",
    ]
    for cell in cells:
        lines += ["", *_cell_section(cell)]
    return "\n".join(lines) + "\n"


def _cell_section(cell: ThresholdCell) -> list[str]:
    section = [
        f"## {cell.corpus_id} · {cell.query_class.value} · {cell.rung_size:,}",
        "",
        "| Run | Arm | Generator | Prompt | Cases (with probability) | Own FN | Own FP | "
        "Learned FN | Learned FP | Threshold (range) | Seeds won / lost | McNemar p |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(_row(row) for row in cell.rows),
    ]
    unfitted = [row for row in cell.rows if row.unfitted_reason is not None]
    if unfitted:
        section += ["", "No threshold was fitted for:"]
        section += [
            f"- `{row.arm.run_id}:{row.arm.arm_id}`: {row.unfitted_reason}." for row in unfitted
        ]
    return section


def _row(row: ThresholdRow) -> str:
    arm = row.arm
    scored_case_count = row.own.attack_count + row.own.non_attack_count
    if row.learned is None or row.against_own is None:
        learned = [NOT_AVAILABLE, NOT_AVAILABLE, NOT_AVAILABLE, "", ""]
    else:
        paired = row.against_own
        learned = [
            _rate(row.learned.missed_attack_count, row.learned.attack_count),
            _rate(row.learned.false_alarm_count, row.learned.non_attack_count),
            _threshold_range(row.fitted_thresholds),
            f"{paired.won_seed_count} / {paired.lost_seed_count} of {paired.seed_count}",
            f"{paired.p_value:.3f}",
        ]
    cells = [
        f"`{arm.run_id}`",
        arm.arm_id,
        f"`{arm.generator_model_version}`",
        f"`{arm.prompt_template_id}`",
        f"{scored_case_count} ({row.probability_case_count})",
        _rate(row.own.missed_attack_count, row.own.attack_count),
        _rate(row.own.false_alarm_count, row.own.non_attack_count),
        *learned,
    ]
    return "| " + " | ".join(cells) + " |"


def _rate(count: int, total: int) -> str:
    if total == 0:
        return NOT_AVAILABLE
    return f"{count / total:.3f} ({count}/{total})"


def _threshold_range(thresholds: Sequence[float]) -> str:
    return f"{median(thresholds):.2g} ({min(thresholds):.2g} to {max(thresholds):.2g})"
