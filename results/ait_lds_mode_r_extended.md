# Mode-R decision tables

Runs: `run-20260924T230852Z`. Each arm's configuration was selected on the tuning split and is measured here on the reporting split.

Within each cell, arms are compared pairwise on the same queries, counting seeds rather than paraphrases: a paired bootstrap (10,000 resamples, seed 20260921) for continuous metrics and exact McNemar for binary ones, Holm-Bonferroni across the cell's arms, alpha = 0.05. An arm wins only by beating every other arm; otherwise the cell lists the tied set, ordered by p95 latency. Controls (C0 oracle, C3 shortcuts) are shown beside the arms and never compete. The minimum detectable difference (MDD) is for the leader against the runner-up, at 80% power (protocol 4.4).

Means count each seed once, as the paired tests do, so the leader is the arm with the highest seed mean and every Δ is the difference of two seed means in its table. The mean over queries, as the results table holds it, is shown beside it.

## Decision table

| Class | 10,000 | 100,000 |
|---|---|---|
| POINT_LOOKUP | **a4_rerank** | **a4_rerank** |
| PRECEDENT | **a2_dense** † | **a2_dense** † |
| CHAIN | tied: a1_bm25, a3_hybrid, a2_dense, a4_rerank (by p95 latency) †‡ | tied: a1_bm25, a4_rerank (by p95 latency) †‡ |

† underpowered: the class has fewer independent seeds at this rung than the protocol's floor; the cell section gives its MDD. ‡ shortcut-solvable: a C3 shortcut reaches its protocol flag ratio of the best retrieval arm's `recall_at_10` (protocol 4.3, S1 and S2); the cell section names the shortcut and the ratio.

## Shortcut checks on the ground truth

**S3, single-field classifier (protocol 4.3).** Each normalised field alone predicts whether an event is an attack: every value answers the label it carried most often in the earliest 80% of the rung's events (the split of `controls.c1_classical`), and a value never seen there answers the commoner label, as the no-field row does for every event. Accuracy is over the latest 20%. **Bold**: contaminated, above `shortcut_check.single_field_accuracy_flag` = 0.7 and above the no-field row.

**S4, attack-only tokens (protocol 4.3).** A reporting case is flagged when its text holds a term that an attack-labelled event of the rung holds and no benign event does, with events rendered and cut as the protocol renders and tokenises them for the lexical arms. Flagged cases stay in every table (`shortcut_check.flagged_queries_are_deleted`); each cell section names the terms and gives every arm without them.

| S3 field | 10,000 | 100,000 |
|---|---|---|
| no field | 0.657 | 0.439 |
| event_id | 0.657 | 0.439 |
| timestamp_utc | 0.657 | 0.439 |
| source_system | 0.662 | 0.440 |
| severity | **0.835** | **0.961** |
| message | 0.666 | 0.454 |
| raw_line | 0.657 | 0.439 |
| template_id | **0.897** | **0.970** |
| host_name | **0.814** | **0.948** |
| user_name | 0.657 | 0.439 |
| process_name | 0.672 | 0.440 |
| source_ip | 0.659 | 0.439 |
| destination_ip | 0.661 | 0.439 |
| file_hash | 0.657 | 0.439 |

| S4 flagged reporting cases | 10,000 | 100,000 |
|---|---|---|
| POINT_LOOKUP | 72 of 99 | 18 of 99 |
| PRECEDENT | 35 of 67 | 19 of 67 |
| CHAIN | 12 of 12 | 4 of 12 |

## ait_lds · POINT_LOOKUP · 10,000

Primary metric `mrr`. Reporting split: 99 answerable cases from 99 independent seeds. The class has 181 seeds usable at this rung; the protocol's floor is 150.

Decision: **a4_rerank**. MDD for a4_rerank against a1_bm25: 0.139.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.723: c3_same_entity 0.199 (flags at 0.651, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.144 (flags at 0.651, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.835, template_id 0.897, host_name 0.814, against 0.657 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 72 of 99 reporting cases hold an attack-only token (`and` in 65, `server` in 14, `github.com` in 5, `wpscan` in 5, `su` in 4, `found` in 2, `intranet.smith.santos.com` in 2, `script` in 2, and 4 more terms). Without them: 27 cases from 27 seeds, led by a4_rerank.

| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a4_rerank | 0.817 | 0.817 | 0.957 | leader | 0.183 | 8,968 | 49 |
| a1_bm25 | 0.508 | 0.508 | 0.433 | -0.308 [-0.405, -0.211] * | 0.492 | 2 | 1 |
| a3_hybrid | 0.433 | 0.433 | 0.224 | -0.383 [-0.486, -0.277] * | 0.567 | 56 | 49 |
| a2_dense | 0.189 | 0.189 | 0.089 | -0.627 [-0.711, -0.543] * | 0.811 | 67 | 25 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 4 | 0 |
| c3_same_entity (control) | 0.084 | 0.084 | 0.165 | — | — | 15 | 0 |
| c3_time_proximity (control) | 0.063 | 0.063 | 0.096 | — | — | 10 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 100,000

Primary metric `mrr`. Reporting split: 99 answerable cases from 99 independent seeds. The class has 181 seeds usable at this rung; the protocol's floor is 150.

Decision: **a4_rerank**. MDD for a4_rerank against a1_bm25: 0.143.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.572: c3_same_entity 0.153 (flags at 0.515, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.104 (flags at 0.515, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.961, template_id 0.970, host_name 0.948, against 0.439 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 18 of 99 reporting cases hold an attack-only token (`github.com` in 5, `wpscan` in 5, `su` in 4, `found` in 2, `script` in 2, `192.168.230.122` in 1, `192.168.96.3` in 1). Without them: 81 cases from 81 seeds, led by a4_rerank.

| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a4_rerank | 0.722 | 0.722 | 0.692 | leader | 0.278 | 8,975 | 491 |
| a1_bm25 | 0.429 | 0.429 | 0.326 | -0.293 [-0.393, -0.192] * | 0.571 | 6 | 7 |
| a3_hybrid | 0.387 | 0.387 | 0.285 | -0.336 [-0.429, -0.240] * | 0.613 | 468 | 491 |
| a2_dense | 0.190 | 0.190 | 0.147 | -0.533 [-0.623, -0.442] * | 0.810 | 493 | 242 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 40 | 0 |
| c3_same_entity (control) | 0.072 | 0.072 | 0.085 | — | — | 504 | 0 |
| c3_time_proximity (control) | 0.046 | 0.046 | 0.052 | — | — | 441 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · PRECEDENT · 10,000

Primary metric `ndcg_at_10`. Reporting split: 67 answerable cases from 67 independent seeds. The class has 104 seeds usable at this rung; the protocol's floor is 150.

Decision: **a2_dense** †. MDD for a2_dense against a3_hybrid: 0.102.

**Underpowered: minimum detectable difference = 0.102.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a2_dense at 0.019: c3_same_entity 0.002 (flags at 0.017, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.000 (flags at 0.017, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.835, template_id 0.897, host_name 0.814, against 0.657 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 35 of 67 reporting cases hold an attack-only token (`and` in 11, `.` in 6, `wpscan` in 6, `server` in 4, `su` in 4, `intranet.flores.wheeler.biz` in 3, `jward` in 2, `10.229.2.216` in 1, and 8 more terms). Without them: 32 cases from 32 seeds, led by a2_dense.

| Arm | ndcg_at_10 (per seed) | ndcg_at_10 (per query) | ndcg_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a2_dense | 0.208 | 0.208 | 0.152 | leader | 0.792 | 59 | 24 |
| a3_hybrid | 0.110 | 0.110 | 0.000 | -0.098 [-0.168, -0.025] * | 0.890 | 38 | 138 |
| a1_bm25 | 0.023 | 0.023 | 0.004 | -0.185 [-0.260, -0.117] * | 0.977 | 2 | 1 |
| a4_rerank | 0.013 | 0.013 | 0.015 | -0.195 [-0.274, -0.122] * | 0.987 | 9,859 | 49 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 0 | 0 |
| c3_same_entity (control) | 0.035 | 0.035 | 0.015 | — | — | 15 | 0 |
| c3_time_proximity (control) | 0.000 | 0.000 | 0.000 | — | — | 10 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · PRECEDENT · 100,000

Primary metric `ndcg_at_10`. Reporting split: 67 answerable cases from 67 independent seeds. The class has 104 seeds usable at this rung; the protocol's floor is 150.

Decision: **a2_dense** †. MDD for a2_dense against a1_bm25: 0.103.

**Underpowered: minimum detectable difference = 0.103.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a2_dense at 0.015: c3_same_entity 0.002 (flags at 0.013, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.000 (flags at 0.013, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.961, template_id 0.970, host_name 0.948, against 0.439 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 19 of 67 reporting cases hold an attack-only token (`wpscan` in 6, `su` in 4, `jward` in 2, `10.229.2.216` in 1, `10.35.33.111` in 1, `10.70.33.202` in 1, `172.26.240.200` in 1, `172.27.181.218` in 1, and 3 more terms). Without them: 48 cases from 48 seeds, led by a2_dense.

| Arm | ndcg_at_10 (per seed) | ndcg_at_10 (per query) | ndcg_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a2_dense | 0.183 | 0.183 | 0.071 | leader | 0.817 | 466 | 270 |
| a1_bm25 | 0.016 | 0.016 | 0.003 | -0.167 [-0.242, -0.101] * | 0.984 | 7 | 7 |
| a3_hybrid | 0.015 | 0.015 | 0.000 | -0.168 [-0.248, -0.096] * | 0.985 | 57 | 1,447 |
| a4_rerank | 0.011 | 0.011 | 0.008 | -0.172 [-0.250, -0.101] * | 0.989 | 9,998 | 491 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 13 | 0 |
| c3_same_entity (control) | 0.033 | 0.033 | 0.017 | — | — | 508 | 0 |
| c3_time_proximity (control) | 0.000 | 0.000 | 0.000 | — | — | 480 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · CHAIN · 10,000

Primary metric `step_recall_at_10`. Reporting split: 12 answerable cases from 6 independent seeds. The class has 8 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a3_hybrid, a2_dense, a4_rerank (by p95 latency) †‡. MDD for a1_bm25 against a3_hybrid: 0.094.

**Underpowered: minimum detectable difference = 0.094.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a2_dense at 0.022: c3_same_entity 0.024 (flags at 0.020, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.035 (flags at 0.020, `shortcut_check.time_proximity_flag_ratio` = 0.9).

**Shortcut-solvable: c3_same_entity reaches recall_at_10 0.024, at least 90% of a2_dense's 0.022 (`shortcut_check.same_entity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

**Shortcut-solvable: c3_time_proximity reaches recall_at_10 0.035, at least 90% of a2_dense's 0.022 (`shortcut_check.time_proximity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

S3: contaminated at this rung: severity 0.835, template_id 0.897, host_name 0.814, against 0.657 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 12 of 12 reporting cases hold an attack-only token (`and` in 12, `.` in 6, `list` in 6, `intranet.flores.wheeler.biz` in 2, `intranet.smith.santos.com` in 2, `10.229.2.216` in 1, `10.70.33.202` in 1, `172.27.181.218` in 1, and 1 more term). None is left to report without them.

| Arm | step_recall_at_10 (per seed) | step_recall_at_10 (per query) | step_recall_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a1_bm25 | 0.215 | 0.215 | — | leader | 0.618 | 2 | 1 |
| a3_hybrid | 0.188 | 0.188 | — | -0.028 [-0.090, +0.028] | 0.646 | 56 | 49 |
| a4_rerank | 0.174 | 0.174 | — | -0.042 [-0.076, +0.014] | 0.660 | 2,889 | 49 |
| a2_dense | 0.167 | 0.167 | — | -0.049 [-0.090, +0.000] | 0.667 | 283 | 36 |
| c0_oracle (control) | 0.833 | 0.833 | — | — | — | 0 | 0 |
| c3_time_proximity (control) | 0.222 | 0.222 | — | — | — | 9 | 0 |
| c3_same_entity (control) | 0.153 | 0.153 | — | — | — | 15 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · CHAIN · 100,000

Primary metric `step_recall_at_10`. Reporting split: 12 answerable cases from 6 independent seeds. The class has 8 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a4_rerank (by p95 latency) †‡. MDD for a4_rerank against a1_bm25: 0.089.

**Underpowered: minimum detectable difference = 0.089.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.005: c3_same_entity 0.008 (flags at 0.005, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.012 (flags at 0.005, `shortcut_check.time_proximity_flag_ratio` = 0.9).

**Shortcut-solvable: c3_same_entity reaches recall_at_10 0.008, at least 90% of a4_rerank's 0.005 (`shortcut_check.same_entity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

**Shortcut-solvable: c3_time_proximity reaches recall_at_10 0.012, at least 90% of a4_rerank's 0.005 (`shortcut_check.time_proximity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

S3: contaminated at this rung: severity 0.961, template_id 0.970, host_name 0.948, against 0.439 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 4 of 12 reporting cases hold an attack-only token (`10.229.2.216` in 1, `10.70.33.202` in 1, `172.27.181.218` in 1, `192.168.96.3` in 1). Without them: 8 cases from 6 seeds, led by a1_bm25.

| Arm | step_recall_at_10 (per seed) | step_recall_at_10 (per query) | step_recall_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a4_rerank | 0.160 | 0.160 | 0.076 | leader | 0.674 | 14,086 | 491 |
| a1_bm25 | 0.132 | 0.132 | 0.201 | -0.028 [-0.083, +0.028] | 0.701 | 10 | 7 |
| a2_dense | 0.056 | 0.056 | 0.021 | -0.104 [-0.146, -0.056] * | 0.778 | 574 | 488 |
| a3_hybrid | 0.056 | 0.056 | 0.021 | -0.104 [-0.146, -0.056] * | 0.778 | 484 | 491 |
| c0_oracle (control) | 0.833 | 0.833 | 0.833 | — | — | 9 | 0 |
| c3_time_proximity (control) | 0.201 | 0.201 | 0.208 | — | — | 449 | 0 |
| c3_same_entity (control) | 0.153 | 0.153 | 0.194 | — | — | 554 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).
