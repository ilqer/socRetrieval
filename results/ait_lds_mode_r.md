# Mode-R decision tables

Runs: `run-20260924T104546Z`, `run-20260924T104621Z`. Each arm's configuration was selected on the tuning split and is measured here on the reporting split.

Within each cell, arms are compared pairwise on the same queries, counting seeds rather than paraphrases: a paired bootstrap (10,000 resamples, seed 20260921) for continuous metrics and exact McNemar for binary ones, Holm-Bonferroni across the cell's arms, alpha = 0.05. An arm wins only by beating every other arm; otherwise the cell lists the tied set, ordered by p95 latency. Controls (C0 oracle, C3 shortcuts) are shown beside the arms and never compete. The minimum detectable difference (MDD) is for the leader against the runner-up, at 80% power (protocol 4.4).

Means count each seed once, as the paired tests do, so the leader is the arm with the highest seed mean and every Δ is the difference of two seed means in its table. The mean over queries, as the results table holds it, is shown beside it.

## Decision table

| Class | 1,000 | 10,000 | 100,000 |
|---|---|---|---|
| POINT_LOOKUP | tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) † | tied: a1_bm25, a4_rerank (by p95 latency) | **a4_rerank** |
| PRECEDENT | not measured | tied: a3_hybrid, a2_dense (by p95 latency) † | tied: a1_bm25, a2_dense, a3_hybrid (by p95 latency) † |
| CHAIN | not measured | tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) †‡ | tied: a1_bm25, a4_rerank (by p95 latency) †‡ |

† underpowered: the class has fewer independent seeds at this rung than the protocol's floor; the cell section gives its MDD. ‡ shortcut-solvable: a C3 shortcut reaches its protocol flag ratio of the best retrieval arm's `recall_at_10` (protocol 4.3, S1 and S2); the cell section names the shortcut and the ratio.

## ait_lds · POINT_LOOKUP · 1,000

Primary metric `mrr`. Reporting split: 12 answerable cases from 12 independent seeds. The class has 22 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) †. MDD for a3_hybrid against a1_bm25: 0.380.

**Underpowered: minimum detectable difference = 0.380.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a1_bm25 at 0.787: c3_same_entity 0.250 (flags at 0.709, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.208 (flags at 0.709, `shortcut_check.time_proximity_flag_ratio` = 0.9).

| Arm | mrr (per seed) | mrr (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a3_hybrid | 0.762 | 0.762 | leader | 0.238 | 47 | 6 |
| a1_bm25 | 0.684 | 0.684 | -0.078 [-0.329, +0.176] | 0.316 | 0 | 0 |
| a4_rerank | 0.535 | 0.535 | -0.226 [-0.495, +0.069] | 0.465 | 3,172 | 6 |
| a2_dense | 0.498 | 0.498 | -0.264 [-0.487, -0.073] * | 0.502 | 63 | 6 |
| c0_oracle (control) | 1.000 | 1.000 | — | — | 0 | 0 |
| c3_same_entity (control) | 0.106 | 0.106 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.103 | 0.103 | — | — | 0 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 10,000

Primary metric `mrr`. Reporting split: 99 answerable cases from 99 independent seeds. The class has 181 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a4_rerank (by p95 latency). MDD for a4_rerank against a1_bm25: 0.136.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.528: c3_same_entity 0.199 (flags at 0.475, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.144 (flags at 0.475, `shortcut_check.time_proximity_flag_ratio` = 0.9).

| Arm | mrr (per seed) | mrr (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a4_rerank | 0.565 | 0.565 | leader | 0.435 | 1,687 | 49 |
| a1_bm25 | 0.508 | 0.508 | -0.057 [-0.148, +0.039] | 0.492 | 0 | 1 |
| a3_hybrid | 0.433 | 0.433 | -0.132 [-0.223, -0.037] * | 0.567 | 109 | 49 |
| a2_dense | 0.189 | 0.189 | -0.375 [-0.463, -0.286] * | 0.811 | 125 | 25 |
| c0_oracle (control) | 1.000 | 1.000 | — | — | 16 | 0 |
| c3_same_entity (control) | 0.084 | 0.084 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.063 | 0.063 | — | — | 78 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 100,000

Primary metric `mrr`. Reporting split: 99 answerable cases from 99 independent seeds. The class has 181 seeds usable at this rung; the protocol's floor is 150.

Decision: **a4_rerank**. MDD for a4_rerank against a1_bm25: 0.145.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.451: c3_same_entity 0.153 (flags at 0.406, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.104 (flags at 0.406, `shortcut_check.time_proximity_flag_ratio` = 0.9).

| Arm | mrr (per seed) | mrr (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a4_rerank | 0.586 | 0.586 | leader | 0.414 | 1,766 | 489 |
| a1_bm25 | 0.429 | 0.429 | -0.156 [-0.256, -0.055] * | 0.571 | 0 | 6 |
| a3_hybrid | 0.387 | 0.387 | -0.199 [-0.295, -0.100] * | 0.613 | 390 | 489 |
| a2_dense | 0.190 | 0.190 | -0.396 [-0.488, -0.299] * | 0.810 | 391 | 242 |
| c0_oracle (control) | 1.000 | 1.000 | — | — | 47 | 0 |
| c3_same_entity (control) | 0.072 | 0.072 | — | — | 422 | 0 |
| c3_time_proximity (control) | 0.046 | 0.046 | — | — | 344 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · PRECEDENT · 10,000

Primary metric `ndcg_at_10`. Reporting split: 67 answerable cases from 67 independent seeds. The class has 104 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a3_hybrid, a2_dense (by p95 latency) †. MDD for a2_dense against a3_hybrid: 0.052.

**Underpowered: minimum detectable difference = 0.052.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a2_dense at 0.011: c3_same_entity 0.002 (flags at 0.009, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.000 (flags at 0.009, `shortcut_check.time_proximity_flag_ratio` = 0.9).

| Arm | ndcg_at_10 (per seed) | ndcg_at_10 (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a2_dense | 0.139 | 0.139 | leader | 0.861 | 62 | 137 |
| a3_hybrid | 0.110 | 0.110 | -0.029 [-0.068, -0.000] | 0.890 | 47 | 137 |
| a1_bm25 | 0.023 | 0.023 | -0.115 [-0.196, -0.043] * | 0.977 | 0 | 1 |
| a4_rerank | 0.001 | 0.001 | -0.138 [-0.217, -0.069] * | 0.999 | 1,859 | 49 |
| c0_oracle (control) | 1.000 | 1.000 | — | — | 0 | 0 |
| c3_same_entity (control) | 0.035 | 0.035 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.000 | 0.000 | — | — | 63 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · PRECEDENT · 100,000

Primary metric `ndcg_at_10`. Reporting split: 67 answerable cases from 67 independent seeds. The class has 104 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a2_dense, a3_hybrid (by p95 latency) †. MDD for a2_dense against a1_bm25: 0.079.

**Underpowered: minimum detectable difference = 0.079.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a2_dense at 0.003: c3_same_entity 0.002 (flags at 0.003, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.000 (flags at 0.003, `shortcut_check.time_proximity_flag_ratio` = 0.9).

| Arm | ndcg_at_10 (per seed) | ndcg_at_10 (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a2_dense | 0.054 | 0.054 | leader | 0.946 | 47 | 1,431 |
| a1_bm25 | 0.016 | 0.016 | -0.038 [-0.099, +0.010] | 0.984 | 16 | 6 |
| a3_hybrid | 0.015 | 0.015 | -0.039 [-0.090, -0.001] | 0.985 | 63 | 1,433 |
| a4_rerank | 0.001 | 0.001 | -0.053 [-0.111, -0.009] * | 0.999 | 2,078 | 489 |
| c0_oracle (control) | 1.000 | 1.000 | — | — | 16 | 0 |
| c3_same_entity (control) | 0.033 | 0.033 | — | — | 407 | 0 |
| c3_time_proximity (control) | 0.000 | 0.000 | — | — | 359 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · CHAIN · 10,000

Primary metric `step_recall_at_10`. Reporting split: 12 answerable cases from 6 independent seeds. The class has 8 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) †‡. MDD for a1_bm25 against a4_rerank: 0.092.

**Underpowered: minimum detectable difference = 0.092.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.021: c3_same_entity 0.024 (flags at 0.019, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.035 (flags at 0.019, `shortcut_check.time_proximity_flag_ratio` = 0.9).

**Shortcut-solvable: c3_same_entity reaches recall_at_10 0.024, at least 90% of a4_rerank's 0.021 (`shortcut_check.same_entity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

**Shortcut-solvable: c3_time_proximity reaches recall_at_10 0.035, at least 90% of a4_rerank's 0.021 (`shortcut_check.time_proximity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

| Arm | step_recall_at_10 (per seed) | step_recall_at_10 (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a1_bm25 | 0.215 | 0.215 | leader | 0.618 | 0 | 1 |
| a4_rerank | 0.208 | 0.208 | -0.007 [-0.062, +0.056] | 0.625 | 3,563 | 49 |
| a3_hybrid | 0.188 | 0.188 | -0.028 [-0.090, +0.028] | 0.646 | 125 | 49 |
| a2_dense | 0.104 | 0.104 | -0.111 [-0.174, -0.035] * | 0.729 | 63 | 49 |
| c0_oracle (control) | 0.833 | 0.833 | — | — | 15 | 0 |
| c3_time_proximity (control) | 0.222 | 0.222 | — | — | 109 | 0 |
| c3_same_entity (control) | 0.153 | 0.153 | — | — | 16 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · CHAIN · 100,000

Primary metric `step_recall_at_10`. Reporting split: 12 answerable cases from 6 independent seeds. The class has 8 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a4_rerank (by p95 latency) †‡. MDD for a4_rerank against a1_bm25: 0.089.

**Underpowered: minimum detectable difference = 0.089.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.005: c3_same_entity 0.008 (flags at 0.005, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.012 (flags at 0.005, `shortcut_check.time_proximity_flag_ratio` = 0.9).

**Shortcut-solvable: c3_same_entity reaches recall_at_10 0.008, at least 90% of a4_rerank's 0.005 (`shortcut_check.same_entity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

**Shortcut-solvable: c3_time_proximity reaches recall_at_10 0.012, at least 90% of a4_rerank's 0.005 (`shortcut_check.time_proximity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

| Arm | step_recall_at_10 (per seed) | step_recall_at_10 (per query) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|
| a4_rerank | 0.160 | 0.160 | leader | 0.674 | 3,938 | 489 |
| a1_bm25 | 0.132 | 0.132 | -0.028 [-0.083, +0.028] | 0.701 | 16 | 7 |
| a2_dense | 0.056 | 0.056 | -0.104 [-0.146, -0.056] * | 0.778 | 484 | 486 |
| a3_hybrid | 0.056 | 0.056 | -0.104 [-0.146, -0.056] * | 0.778 | 375 | 489 |
| c0_oracle (control) | 0.833 | 0.833 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.201 | 0.201 | — | — | 344 | 0 |
| c3_same_entity (control) | 0.153 | 0.153 | — | — | 188 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).
