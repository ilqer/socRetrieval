# Verdict-step comparison

Runs: `run-20260924T164733Z`, `run-20260924T201949Z`, `run-20260925T060126Z`, `run-20260925T060844Z`. Each row is one run's arm, a variant of the verdict step: the evidence is what the arm retrieved (for C0, exactly the gold events) and the generator, prompt or reasoning setting is what varies.

FN rate is over attacks, where an abstention or unreadable reply counts as a miss; FP rate is over the cases that are not attacks; unreadable is over every case. Tokens per case are input plus output, p95 latency is the verdict generation's. AUROC is how well `malicious_probability` ranks attacks above the rest, over the cases that carry one (n/a: the run did not record it, or only one side carries it).

McNemar is exact and two-sided against the cell's baseline, on the cases both answered readably without abstaining, a case being correct when an attack came back malicious or a case that is not an attack did not. Paraphrases of one seed are averaged into one cluster first; won and lost count the seeds where the variant was right more, or less, often than the baseline. p-values are not corrected for the number of variants.

## ait_lds · POINT_LOOKUP · 10,000

Baseline `run-20260924T164733Z:a4_rerank`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T164733Z` | a4_rerank | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.846 | 0.071 | 0.025 | 1,523 | 2,279 | n/a | baseline |  |  |
| `run-20260924T164733Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.769 | 0.000 | 0.000 | 1,100 | 2,236 | n/a | 31 (31 seeds) | 2 / 0 | 0.500 |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 127 | 0.500 | 0.000 | 0.000 | 1,065 | 2,436 | 0.975 (127) | 31 (31 seeds) | 8 / 0 | 0.008 |
| `run-20260925T060126Z` | a4_rerank | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 127 | 0.415 | 0.156 | 0.031 | 1,539 | 2,679 | 0.758 (123) | 39 (39 seeds) | 10 / 1 | 0.012 |

## ait_lds · POINT_LOOKUP · 100,000

Baseline `run-20260924T164733Z:a4_rerank`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T164733Z` | a4_rerank | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.808 | 0.214 | 0.025 | 1,517 | 5,443 | n/a | baseline |  |  |
| `run-20260924T164733Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.731 | 0.000 | 0.000 | 1,092 | 2,308 | n/a | 31 (31 seeds) | 4 / 2 | 0.688 |

## ait_lds · PRECEDENT · 10,000

Baseline `run-20260924T164733Z:a4_rerank`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T164733Z` | a4_rerank | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.892 | 0.333 | 0.000 | 2,846 | 4,022 | n/a | baseline |  |  |
| `run-20260924T164733Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.730 | 0.000 | 0.000 | 2,573 | 3,331 | n/a | 37 (37 seeds) | 7 / 1 | 0.070 |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 73 | 0.284 | 0.000 | 0.000 | 2,497 | 3,676 | 1.000 (73) | 32 (32 seeds) | 21 / 0 | 0.000 |
| `run-20260925T060844Z` | a7_template_signature | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 73 | 0.522 | 0.167 | 0.301 | 2,565 | 4,220 | 0.000 (51) | 28 (28 seeds) | 16 / 0 | 0.000 |

## ait_lds · PRECEDENT · 100,000

Baseline `run-20260924T164733Z:a4_rerank`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T164733Z` | a4_rerank | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.892 | 0.000 | 0.000 | 2,756 | 7,711 | n/a | baseline |  |  |
| `run-20260924T164733Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 40 | 0.784 | 0.000 | 0.000 | 2,481 | 3,684 | n/a | 37 (37 seeds) | 7 / 3 | 0.344 |
