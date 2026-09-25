"""The verdict-step comparison as Markdown: one table per cell, one row per variant.

Nothing here is a decision, so there is no decision table: each row is a variant's rates and
costs, its AUROC, and its McNemar against the baseline, uncorrected for the number of variants.
"""

from __future__ import annotations

from collections.abc import Sequence

from bakeoff.domain.verdict_step_comparison import VerdictStepCell, VerdictStepRow

NOT_AVAILABLE = "n/a"


def render_verdict_step_tables(cells: Sequence[VerdictStepCell], run_names: Sequence[str]) -> str:
    lines = [
        "# Verdict-step comparison",
        "",
        f"Runs: {', '.join(f'`{name}`' for name in run_names)}. Each row is one run's arm, a "
        "variant of the verdict step: the evidence is what the arm retrieved (for C0, exactly the "
        "gold events) and the generator, prompt or reasoning setting is what varies.",
        "",
        "FN rate is over attacks, where an abstention or unreadable reply counts as a miss; FP "
        "rate is over the cases that are not attacks; unreadable is over every case. Tokens per "
        "case are input plus output, p95 latency is the verdict generation's. AUROC is how well "
        "`malicious_probability` ranks attacks above the rest, over the cases that carry one "
        f"({NOT_AVAILABLE}: the run did not record it, or only one side carries it).",
        "",
        "McNemar is exact and two-sided against the cell's baseline, on the cases both answered "
        "readably without abstaining, a case being correct when an attack came back malicious or "
        "a case that is not an attack did not. Paraphrases of one seed are averaged into one "
        "cluster first; won and lost count the seeds where the variant was right more, or less, "
        "often than the baseline. p-values are not corrected for the number of variants.",
    ]
    for cell in cells:
        lines += ["", *_cell_section(cell)]
    return "\n".join(lines) + "\n"


def _cell_section(cell: VerdictStepCell) -> list[str]:
    baseline = (
        f"Baseline `{cell.baseline_key}`."
        if cell.baseline_key is not None
        else "The named baseline did not measure this cell, so nothing is paired."
    )
    return [
        f"## {cell.corpus_id} · {cell.query_class.value} · {cell.rung_size:,}",
        "",
        baseline,
        "",
        "| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | "
        "Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost "
        "| McNemar p |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(_row(row) for row in cell.rows),
    ]


def _row(row: VerdictStepRow) -> str:
    arm = row.arm
    auroc = f"{row.auroc:.3f} ({row.auroc_case_count})" if row.auroc is not None else NOT_AVAILABLE
    paired = row.against_baseline
    if paired is None:
        pairing = ["baseline", "", ""]
    else:
        pairing = [
            f"{paired.both_answered_case_count} ({paired.seed_count} seeds)",
            f"{paired.won_seed_count} / {paired.lost_seed_count}",
            f"{paired.p_value:.3f}",
        ]
    cells = [
        f"`{arm.run_id}`",
        arm.arm_id,
        f"`{arm.generator_model_version}`",
        f"`{arm.prompt_template_id}`",
        str(len(arm.cases)),
        f"{arm.false_negative_rate:.3f}",
        f"{arm.false_positive_rate:.3f}",
        f"{arm.unreadable_reply_rate:.3f}",
        f"{arm.tokens_per_case:,.0f}",
        f"{arm.p95_latency_ms:,.0f}",
        auroc,
        *pairing,
    ]
    return "| " + " | ".join(cells) + " |"
