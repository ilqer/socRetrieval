# Verdict-step comparison

Runs: `run-20260924T201326Z`, `run-20260924T201949Z`, `run-20260924T202549Z`, `run-20260924T203153Z`, `run-20260924T204300Z`, `run-20260924T205039Z`, `run-20260924T210115Z`, `run-20260924T211454Z`, `run-20260924T214352Z`. Each row is one run's arm, a variant of the verdict step: the evidence is what the arm retrieved (for C0, exactly the gold events) and the generator, prompt or reasoning setting is what varies.

FN rate is over attacks, where an abstention or unreadable reply counts as a miss; FP rate is over the cases that are not attacks; unreadable is over every case. Tokens per case are input plus output, p95 latency is the verdict generation's. AUROC is how well `malicious_probability` ranks attacks above the rest, over the cases that carry one (n/a: the run did not record it, or only one side carries it).

McNemar is exact and two-sided against the cell's baseline, on the cases both answered readably without abstaining, a case being correct when an attack came back malicious or a case that is not an attack did not. Paraphrases of one seed are averaged into one cluster first; won and lost count the seeds where the variant was right more, or less, often than the baseline. p-values are not corrected for the number of variants.

## ait_lds · POINT_LOOKUP · 10,000

Baseline `run-20260924T201326Z:c0_oracle`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T201326Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 127 | 0.756 | 0.000 | 0.000 | 1,050 | 2,548 | 0.951 (127) | baseline |  |  |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 127 | 0.500 | 0.000 | 0.000 | 1,065 | 2,436 | 0.975 (127) | 99 (99 seeds) | 24 / 3 | 0.000 |
| `run-20260924T202549Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4` | 127 | 0.476 | 0.000 | 0.000 | 1,141 | 2,441 | 0.968 (127) | 99 (99 seeds) | 25 / 2 | 0.000 |
| `run-20260924T203153Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none verdict_stages=2 notes=event-notes-v1` | `verdict-prompt-v2` | 127 | 0.720 | 0.000 | 0.000 | 2,121 | 5,254 | 0.934 (127) | 99 (99 seeds) | 6 / 3 | 0.508 |
| `run-20260924T204300Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=none` | `verdict-prompt-v2` | 127 | 0.890 | 0.000 | 0.118 | 1,052 | 3,031 | 0.927 (112) | 82 (82 seeds) | 5 / 7 | 0.774 |
| `run-20260924T205039Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=none` | `verdict-prompt-v2` | 127 | 0.878 | 0.000 | 0.008 | 1,055 | 3,933 | 0.830 (126) | 98 (98 seeds) | 3 / 13 | 0.021 |
| `run-20260924T210115Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=medium` | `verdict-prompt-v2` | 40 | 0.500 | 0.000 | 0.000 | 1,560 | 8,851 | 0.967 (40) | 31 (31 seeds) | 8 / 0 | 0.008 |
| `run-20260924T211454Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=medium` | `verdict-prompt-v2` | 40 | 0.731 | 0.000 | 0.375 | 1,733 | 35,609 | 0.877 (25) | 12 (12 seeds) | 5 / 0 | 0.062 |
| `run-20260924T214352Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=medium` | `verdict-prompt-v2` | 40 | 0.692 | 0.000 | 0.000 | 1,402 | 9,414 | 0.819 (40) | 31 (31 seeds) | 4 / 1 | 0.375 |

## ait_lds · PRECEDENT · 10,000

Baseline `run-20260924T201326Z:c0_oracle`.

| Run | Arm | Generator | Prompt | Cases | FN rate | FP rate | Unreadable | Tokens per case | p95 latency (ms) | AUROC (cases) | Both answered | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T201326Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 73 | 0.716 | 0.000 | 0.000 | 2,510 | 3,830 | 0.985 (73) | baseline |  |  |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 73 | 0.284 | 0.000 | 0.000 | 2,497 | 3,676 | 1.000 (73) | 60 (60 seeds) | 29 / 0 | 0.000 |
| `run-20260924T202549Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4` | 73 | 0.328 | 0.000 | 0.000 | 2,597 | 3,426 | 1.000 (73) | 67 (67 seeds) | 26 / 0 | 0.000 |
| `run-20260924T203153Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none verdict_stages=2 notes=event-notes-v1` | `verdict-prompt-v2` | 73 | 0.597 | 0.000 | 0.000 | 4,996 | 6,386 | 0.955 (73) | 67 (67 seeds) | 8 / 0 | 0.008 |
| `run-20260924T204300Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=none` | `verdict-prompt-v2` | 73 | 0.761 | 0.000 | 0.192 | 2,402 | 4,094 | 1.000 (59) | 31 (31 seeds) | 3 / 0 | 0.250 |
| `run-20260924T205039Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=none` | `verdict-prompt-v2` | 73 | 0.672 | 0.000 | 0.000 | 2,528 | 6,900 | 1.000 (73) | 63 (63 seeds) | 6 / 3 | 0.508 |
| `run-20260924T210115Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=medium` | `verdict-prompt-v2` | 40 | 0.568 | 0.000 | 0.150 | 3,436 | 34,558 | 0.957 (34) | 28 (28 seeds) | 6 / 0 | 0.031 |
| `run-20260924T211454Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=medium` | `verdict-prompt-v2` | 40 | 0.784 | 0.000 | 0.375 | 3,466 | 36,019 | 0.652 (25) | 12 (12 seeds) | 3 / 0 | 0.250 |
| `run-20260924T214352Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=medium` | `verdict-prompt-v2` | 40 | 0.405 | 0.000 | 0.025 | 3,259 | 27,466 | 0.806 (39) | 29 (29 seeds) | 12 / 0 | 0.000 |
