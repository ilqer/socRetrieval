# Verdict-step comparison

Runs: `run-20260924T201326Z`, `run-20260925T055527Z`, `run-20260924T201949Z`, `run-20260925T055727Z`, `run-20260924T202549Z`, `run-20260925T055928Z`. Each row is one run's arm, a variant of the verdict step: the evidence is what the arm retrieved (for C0, exactly the gold events) and the generator, prompt or reasoning setting is what varies.

FN rate is over attacks, where an abstention or unreadable reply counts as a miss; FP rate is over the cases that are not attacks; unreadable is over every case. Tokens per case are input plus output, p95 latency is the verdict generation's. AUROC is how well `malicious_probability` ranks attacks above the rest, over the cases that carry one (n/a: the run did not record it, or only one side carries it).

McNemar is exact and two-sided against the cell's baseline, on the cases both answered readably without abstaining, a case being correct when an attack came back malicious or a case that is not an attack did not. Paraphrases of one seed are averaged into one cluster first; won and lost count the seeds where the variant was right more, or less, often than the baseline. p-values are not corrected for the number of variants.

## ait_lds · POINT_LOOKUP · 10,000

Baseline `run-20260924T201326Z:c0_oracle`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T201326Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 127 | 0.756 | 0.000 | 0.000 | 1,050 | 2,548 | 0.951 (127) | baseline |  |  |
| `run-20260925T055527Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2+question-only` | 127 | 1.000 | 0.000 | 0.000 | 409 | 630 | 0.715 (127) | 0 (0 seeds) | 0 / 0 | 1.000 |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 127 | 0.500 | 0.000 | 0.000 | 1,065 | 2,436 | 0.975 (127) | 99 (99 seeds) | 24 / 3 | 0.000 |
| `run-20260925T055727Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3+question-only` | 127 | 1.000 | 0.000 | 0.000 | 426 | 683 | 0.537 (127) | 0 (0 seeds) | 0 / 0 | 1.000 |
| `run-20260924T202549Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4` | 127 | 0.476 | 0.000 | 0.000 | 1,141 | 2,441 | 0.968 (127) | 99 (99 seeds) | 25 / 2 | 0.000 |
| `run-20260925T055928Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4+question-only` | 127 | 1.000 | 0.000 | 0.000 | 504 | 670 | 0.577 (127) | 0 (0 seeds) | 0 / 0 | 1.000 |

## ait_lds · PRECEDENT · 10,000

Baseline `run-20260924T201326Z:c0_oracle`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T201326Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 73 | 0.716 | 0.000 | 0.000 | 2,510 | 3,830 | 0.985 (73) | baseline |  |  |
| `run-20260925T055527Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2+question-only` | 73 | 1.000 | 0.000 | 0.000 | 492 | 666 | 0.012 (73) | 0 (0 seeds) | 0 / 0 | 1.000 |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 73 | 0.284 | 0.000 | 0.000 | 2,497 | 3,676 | 1.000 (73) | 60 (60 seeds) | 29 / 0 | 0.000 |
| `run-20260925T055727Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3+question-only` | 73 | 1.000 | 0.000 | 0.000 | 505 | 649 | 0.500 (73) | 0 (0 seeds) | 0 / 0 | 1.000 |
| `run-20260924T202549Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4` | 73 | 0.328 | 0.000 | 0.000 | 2,597 | 3,426 | 1.000 (73) | 67 (67 seeds) | 26 / 0 | 0.000 |
| `run-20260925T055928Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4+question-only` | 73 | 1.000 | 0.000 | 0.000 | 585 | 647 | 0.500 (73) | 0 (0 seeds) | 0 / 0 | 1.000 |
