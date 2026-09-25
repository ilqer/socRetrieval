# A threshold learned from the labels

Runs: `run-20260924T201326Z`, `run-20260924T201949Z`, `run-20260924T202549Z`, `run-20260924T203153Z`, `run-20260924T204300Z`, `run-20260924T205039Z`, `run-20260924T210115Z`, `run-20260924T211454Z`, `run-20260924T214352Z`, `run-20260925T055527Z`, `run-20260925T055727Z`, `run-20260925T055928Z`, `run-20260925T060126Z`, `run-20260925T060844Z`. The model says malicious only when it holds malicious likelier than benign, a threshold of 0.5 on `malicious_probability`. Here that threshold is learned from labelled cases instead, and each variant is scored both ways.

Each seed is judged by a threshold fitted on every other seed of the same row, its paraphrases held out with it, so no case is judged by a threshold that saw its label. The threshold maximises Youden's J (the share of attacks called malicious less the share of other cases called malicious); a case at or above it is called malicious. A case with no probability keeps the model's outcome; null cases are left out.

FN rate is over attacks, where an abstention or unreadable reply counts as a miss; FP rate is over the cases that are not attacks. Threshold is the median of the fitted thresholds and their range. McNemar is exact and two-sided, the learned threshold against the model's own label, on every scored case; won and lost count the seeds the threshold got right more, or less, often. p-values are not corrected for the number of rows.

## ait_lds · POINT_LOOKUP · 10,000

| Run | Arm | Generator | Prompt | Cases (with probability) | Own FN | Own FP | Learned FN | Learned FP | Threshold (range) | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T201326Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 127 (127) | 0.756 (62/82) | 0.000 (0/45) | 0.073 (6/82) | 0.133 (6/45) | 2e-08 (1.9e-08 to 2.1e-08) | 56 / 6 of 127 | 0.000 |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 127 (127) | 0.500 (41/82) | 0.000 (0/45) | 0.110 (9/82) | 0.044 (2/45) | 6.6e-06 (3.6e-06 to 6.7e-06) | 32 / 2 of 127 | 0.000 |
| `run-20260924T202549Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4` | 127 (127) | 0.476 (39/82) | 0.000 (0/45) | 0.122 (10/82) | 0.022 (1/45) | 7.9e-08 (7.2e-08 to 1.2e-07) | 29 / 1 of 127 | 0.000 |
| `run-20260924T203153Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none verdict_stages=2 notes=event-notes-v1` | `verdict-prompt-v2` | 127 (127) | 0.720 (59/82) | 0.000 (0/45) | 0.110 (9/82) | 0.089 (4/45) | 1.2e-08 (1.2e-08 to 1.6e-08) | 50 / 4 of 127 | 0.000 |
| `run-20260924T204300Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=none` | `verdict-prompt-v2` | 127 (112) | 0.890 (73/82) | 0.000 (0/45) | 0.329 (27/82) | 0.067 (3/45) | 0.016 (0.016 to 0.019) | 46 / 3 of 127 | 0.000 |
| `run-20260924T205039Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=none` | `verdict-prompt-v2` | 127 (126) | 0.878 (72/82) | 0.000 (0/45) | 0.268 (22/82) | 0.089 (4/45) | 2.9e-07 (2.5e-07 to 3.9e-07) | 50 / 4 of 127 | 0.000 |
| `run-20260924T210115Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=medium` | `verdict-prompt-v2` | 40 (40) | 0.500 (13/26) | 0.000 (0/14) | 0.154 (4/26) | 0.071 (1/14) | 1.2e-07 (8.4e-08 to 2.5e-07) | 9 / 1 of 40 | 0.021 |
| `run-20260924T211454Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=medium` | `verdict-prompt-v2` | 40 (25) | 0.731 (19/26) | 0.000 (0/14) | 0.577 (15/26) | 0.143 (2/14) | 0.0048 (0.0034 to 0.0051) | 4 / 2 of 40 | 0.688 |
| `run-20260924T214352Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=medium` | `verdict-prompt-v2` | 40 (40) | 0.692 (18/26) | 0.000 (0/14) | 0.423 (11/26) | 0.071 (1/14) | 2.8e-05 (1.9e-05 to 5.3e-05) | 7 / 1 of 40 | 0.070 |
| `run-20260925T055527Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2+question-only` | 127 (127) | 1.000 (82/82) | 0.000 (0/45) | 0.415 (34/82) | 0.178 (8/45) | 5.1e-10 (5e-10 to 6.6e-10) | 48 / 8 of 127 | 0.000 |
| `run-20260925T055727Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3+question-only` | 127 (127) | 1.000 (82/82) | 0.000 (0/45) | 0.927 (76/82) | 0.000 (0/45) | 1.6e-12 (1.6e-12 to 2.6e-12) | 6 / 0 of 127 | 0.031 |
| `run-20260925T055928Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4+question-only` | 127 (127) | 1.000 (82/82) | 0.000 (0/45) | 0.805 (66/82) | 0.022 (1/45) | 5.9e-12 (5.2e-12 to 6e-12) | 16 / 1 of 127 | 0.000 |
| `run-20260925T060126Z` | a4_rerank | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 127 (123) | 0.415 (34/82) | 0.156 (7/45) | 0.390 (32/82) | 0.267 (12/45) | 0.0026 (0.00088 to 0.19) | 2 / 5 of 127 | 0.453 |

## ait_lds · PRECEDENT · 10,000

| Run | Arm | Generator | Prompt | Cases (with probability) | Own FN | Own FP | Learned FN | Learned FP | Threshold (range) | Seeds won / lost | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `run-20260924T201326Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2` | 73 (73) | 0.716 (48/67) | 0.000 (0/6) | 0.030 (2/67) | 0.167 (1/6) | 7.9e-08 (7.5e-08 to 1.5e-07) | 46 / 1 of 73 | 0.000 |
| `run-20260924T201949Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 73 (73) | 0.284 (19/67) | 0.000 (0/6) | 0.000 (0/67) | 0.000 (0/6) | 1.9e-11 (1.9e-11 to 2.7e-11) | 19 / 0 of 73 | 0.000 |
| `run-20260924T202549Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4` | 73 (73) | 0.328 (22/67) | 0.000 (0/6) | 0.015 (1/67) | 0.000 (0/6) | 1.1e-09 (1.1e-09 to 1.3e-07) | 21 / 0 of 73 | 0.000 |
| `run-20260924T203153Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none verdict_stages=2 notes=event-notes-v1` | `verdict-prompt-v2` | 73 (73) | 0.597 (40/67) | 0.000 (0/6) | 0.060 (4/67) | 0.000 (0/6) | 7.1e-07 (6.5e-07 to 8.6e-07) | 36 / 0 of 73 | 0.000 |
| `run-20260924T204300Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=none` | `verdict-prompt-v2` | 73 (59) | 0.761 (51/67) | 0.000 (0/6) | 0.209 (14/67) | 0.000 (0/6) | 0.0031 (0.0031 to 0.0034) | 37 / 0 of 73 | 0.000 |
| `run-20260924T205039Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=none` | `verdict-prompt-v2` | 73 (73) | 0.672 (45/67) | 0.000 (0/6) | 0.000 (0/67) | 0.000 (0/6) | 5.1e-08 (4.8e-08 to 5.3e-08) | 45 / 0 of 73 | 0.000 |
| `run-20260924T210115Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=medium` | `verdict-prompt-v2` | 40 (34) | 0.568 (21/37) | 0.000 (0/3) | 0.216 (8/37) | 0.000 (0/3) | 1.6e-08 (1.2e-08 to 1.8e-08) | 13 / 0 of 40 | 0.000 |
| `run-20260924T211454Z` | c0_oracle | `local-server:qwen3.5-9b reasoning_effort=medium` | `verdict-prompt-v2` | 40 (25) | 0.784 (29/37) | 0.000 (0/3) | 0.595 (22/37) | 0.000 (0/3) | 0.015 (0.011 to 0.015) | 7 / 0 of 40 | 0.016 |
| `run-20260924T214352Z` | c0_oracle | `local-server:qwen3-14b reasoning_effort=medium` | `verdict-prompt-v2` | 40 (39) | 0.405 (15/37) | 0.000 (0/3) | 0.324 (12/37) | 0.333 (1/3) | 0.00032 (5.9e-08 to 0.00071) | 3 / 1 of 40 | 0.625 |
| `run-20260925T055527Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v2+question-only` | 73 (73) | 1.000 (67/67) | 0.000 (0/6) | 1.000 (67/67) | 0.000 (0/6) | 0.5 (0.5 to 0.5) | 0 / 0 of 73 | 1.000 |
| `run-20260925T055727Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3+question-only` | 73 (73) | 1.000 (67/67) | 0.000 (0/6) | 1.000 (67/67) | 0.000 (0/6) | 0.5 (0.5 to 0.5) | 0 / 0 of 73 | 1.000 |
| `run-20260925T055928Z` | c0_oracle | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v4+question-only` | 73 (73) | 1.000 (67/67) | 0.000 (0/6) | 1.000 (67/67) | 0.000 (0/6) | 0.5 (0.5 to 0.5) | 0 / 0 of 73 | 1.000 |
| `run-20260925T060844Z` | a7_template_signature | `local-server:qwen3-8b reasoning_effort=none` | `verdict-prompt-v3` | 73 (51) | 0.522 (35/67) | 0.167 (1/6) | n/a | n/a | n/a |  |  |

No threshold was fitted for:
- `run-20260925T060844Z:a7_template_signature`: 50 attack seed(s) and 1 other seed(s) carry a probability; each side needs 2, so one is left to fit on when a seed is held out.
