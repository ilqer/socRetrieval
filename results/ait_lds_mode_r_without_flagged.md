# Mode-R decision tables

Runs: `run-20260924T122541Z`, `run-20260924T140155Z`, `run-20260924T153532Z`. Each arm's configuration was selected on the tuning split and is measured here on the reporting split.

Left out of every cell: `PL-0164`, `PL-0075`, `PL-0036`, `PL-0022`, `PL-0180`. Their values are dropped and every mean and test is taken over the queries left; p95 latency and build time are as measured, with them.

Within each cell, arms are compared pairwise on the same queries, counting seeds rather than paraphrases: a paired bootstrap (10,000 resamples, seed 20260921) for continuous metrics and exact McNemar for binary ones, Holm-Bonferroni across the cell's arms, alpha = 0.05. An arm wins only by beating every other arm; otherwise the cell lists the tied set, ordered by p95 latency. Controls (C0 oracle, C3 shortcuts) are shown beside the arms and never compete. The minimum detectable difference (MDD) is for the leader against the runner-up, at 80% power (protocol 4.4).

Means count each seed once, as the paired tests do, so the leader is the arm with the highest seed mean and every Δ is the difference of two seed means in its table. The mean over queries, as the results table holds it, is shown beside it.

## Decision table

| Class | 1,000 | 10,000 | 100,000 |
|---|---|---|---|
| POINT_LOOKUP | tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) † | tied: a1_bm25, a4_rerank (by p95 latency) | **a4_rerank** |
| PRECEDENT | not measured | **a7_template_signature** † | **a7_template_signature** † |
| CHAIN | not measured | tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) †‡ | tied: a1_bm25, a4_rerank (by p95 latency) †‡ |

† underpowered: the class has fewer independent seeds at this rung than the protocol's floor; the cell section gives its MDD. ‡ shortcut-solvable: a C3 shortcut reaches its protocol flag ratio of the best retrieval arm's `recall_at_10` (protocol 4.3, S1 and S2); the cell section names the shortcut and the ratio.

## Shortcut checks on the ground truth

**S3, single-field classifier (protocol 4.3).** Each normalised field alone predicts whether an event is an attack: every value answers the label it carried most often in the earliest 80% of the rung's events (the split of `controls.c1_classical`), and a value never seen there answers the commoner label, as the no-field row does for every event. Accuracy is over the latest 20%. **Bold**: contaminated, above `shortcut_check.single_field_accuracy_flag` = 0.7 and above the no-field row.

**S4, attack-only tokens (protocol 4.3).** A reporting case is flagged when its text holds a term that an attack-labelled event of the rung holds and no benign event does, with events rendered and cut as the protocol renders and tokenises them for the lexical arms. Flagged cases stay in every table (`shortcut_check.flagged_queries_are_deleted`); each cell section names the terms and gives every arm without them.

| S3 field | 1,000 | 10,000 | 100,000 |
|---|---|---|---|
| no field | 0.872 | 0.657 | 0.439 |
| event_id | 0.872 | 0.657 | 0.439 |
| timestamp_utc | 0.872 | 0.657 | 0.439 |
| source_system | 0.872 | 0.662 | 0.440 |
| severity | **0.913** | **0.835** | **0.961** |
| message | 0.872 | 0.666 | 0.454 |
| raw_line | 0.872 | 0.657 | 0.439 |
| template_id | **0.980** | **0.897** | **0.970** |
| host_name | 0.872 | **0.814** | **0.948** |
| user_name | 0.872 | 0.657 | 0.439 |
| process_name | 0.872 | 0.672 | 0.440 |
| source_ip | 0.872 | 0.659 | 0.439 |
| destination_ip | 0.872 | 0.661 | 0.439 |
| file_hash | 0.872 | 0.657 | 0.439 |

| S4 flagged reporting cases | 1,000 | 10,000 | 100,000 |
|---|---|---|---|
| POINT_LOOKUP | 9 of 11 | 68 of 95 | 18 of 95 |
| PRECEDENT | not measured | 35 of 67 | 19 of 67 |
| CHAIN | not measured | 12 of 12 | 4 of 12 |

## ait_lds · POINT_LOOKUP · 1,000

Primary metric `mrr`. Reporting split: 11 answerable cases from 11 independent seeds. The class has 21 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) †. MDD for a3_hybrid against a1_bm25: 0.416.

**Underpowered: minimum detectable difference = 0.416.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a1_bm25 at 0.768: c3_same_entity 0.182 (flags at 0.691, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.227 (flags at 0.691, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.913, template_id 0.980, against 0.872 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 9 of 11 reporting cases hold an attack-only token (`and` in 7, `2022` in 2, `intranet.price.fox.org` in 2, `found` in 1, `github.com` in 1, `in` in 1, `not` in 1, `root` in 1, and 4 more terms). Without them: 2 cases from 2 seeds, led by a4_rerank.

| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a3_hybrid | 0.740 | 0.740 | 0.515 | leader | 0.260 | 32 | 5 |
| a1_bm25 | 0.655 | 0.655 | 0.583 | -0.085 [-0.358, +0.192] | 0.345 | 16 | 0 |
| a4_rerank | 0.566 | 0.566 | 0.667 | -0.174 [-0.455, +0.133] | 0.434 | 3,140 | 5 |
| a2_dense | 0.520 | 0.520 | 0.506 | -0.220 [-0.442, -0.025] * | 0.480 | 32 | 5 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.112 | 0.112 | 0.083 | — | — | 15 | 0 |
| c3_same_entity (control) | 0.100 | 0.100 | 0.188 | — | — | 16 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 10,000

Primary metric `mrr`. Reporting split: 95 answerable cases from 95 independent seeds. The class has 176 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a4_rerank (by p95 latency). MDD for a4_rerank against a1_bm25: 0.139.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.515: c3_same_entity 0.208 (flags at 0.463, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.148 (flags at 0.463, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.835, template_id 0.897, host_name 0.814, against 0.657 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 68 of 95 reporting cases hold an attack-only token (`and` in 61, `server` in 14, `github.com` in 5, `wpscan` in 5, `su` in 4, `found` in 2, `intranet.smith.santos.com` in 2, `script` in 2, and 4 more terms). Without them: 27 cases from 27 seeds, led by a4_rerank.

| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a4_rerank | 0.572 | 0.572 | 0.567 | leader | 0.428 | 1,625 | 50 |
| a1_bm25 | 0.524 | 0.524 | 0.433 | -0.047 [-0.146, +0.048] | 0.476 | 0 | 1 |
| a3_hybrid | 0.440 | 0.440 | 0.224 | -0.131 [-0.225, -0.036] * | 0.560 | 46 | 49 |
| a2_dense | 0.193 | 0.193 | 0.089 | -0.378 [-0.467, -0.288] * | 0.807 | 63 | 25 |
| a7_template_signature | 0.167 | 0.167 | 0.417 | -0.404 [-0.502, -0.305] * | 0.833 | 0 | 0 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 16 | 0 |
| c3_same_entity (control) | 0.087 | 0.087 | 0.165 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.064 | 0.064 | 0.096 | — | — | 16 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 100,000

Primary metric `mrr`. Reporting split: 95 answerable cases from 95 independent seeds. The class has 176 seeds usable at this rung; the protocol's floor is 150.

Decision: **a4_rerank**. MDD for a4_rerank against a1_bm25: 0.149.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.449: c3_same_entity 0.159 (flags at 0.404, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.108 (flags at 0.404, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.961, template_id 0.970, host_name 0.948, against 0.439 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 18 of 95 reporting cases hold an attack-only token (`github.com` in 5, `wpscan` in 5, `su` in 4, `found` in 2, `script` in 2, `192.168.230.122` in 1, `192.168.96.3` in 1). Without them: 77 cases from 77 seeds, led by a4_rerank.

| Arm | mrr (per seed) | mrr (per query) | mrr without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a4_rerank | 0.596 | 0.596 | 0.568 | leader | 0.404 | 1,781 | 492 |
| a1_bm25 | 0.447 | 0.447 | 0.342 | -0.149 [-0.254, -0.046] * | 0.553 | 16 | 6 |
| a3_hybrid | 0.387 | 0.387 | 0.280 | -0.209 [-0.308, -0.107] * | 0.613 | 406 | 492 |
| a2_dense | 0.196 | 0.196 | 0.152 | -0.401 [-0.496, -0.301] * | 0.804 | 406 | 245 |
| a7_template_signature | 0.139 | 0.139 | 0.171 | -0.458 [-0.558, -0.352] * | 0.861 | 1 | 1 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 47 | 0 |
| c3_same_entity (control) | 0.074 | 0.074 | 0.088 | — | — | 438 | 0 |
| c3_time_proximity (control) | 0.047 | 0.047 | 0.053 | — | — | 375 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · PRECEDENT · 10,000

Primary metric `ndcg_at_10`. Reporting split: 67 answerable cases from 67 independent seeds. The class has 104 seeds usable at this rung; the protocol's floor is 150.

Decision: **a7_template_signature** †. MDD for a7_template_signature against a2_dense: 0.174.

**Underpowered: minimum detectable difference = 0.174.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a7_template_signature at 0.032: c3_same_entity 0.002 (flags at 0.029, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.000 (flags at 0.029, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.835, template_id 0.897, host_name 0.814, against 0.657 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 35 of 67 reporting cases hold an attack-only token (`and` in 11, `.` in 6, `wpscan` in 6, `server` in 4, `su` in 4, `intranet.flores.wheeler.biz` in 3, `jward` in 2, `10.229.2.216` in 1, and 8 more terms). Without them: 32 cases from 32 seeds, led by a7_template_signature.

| Arm | ndcg_at_10 (per seed) | ndcg_at_10 (per query) | ndcg_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a7_template_signature | 0.364 | 0.364 | 0.156 | leader | 0.636 | 2 | 0 |
| a2_dense | 0.139 | 0.139 | 0.006 | -0.225 [-0.346, -0.105] * | 0.861 | 32 | 140 |
| a3_hybrid | 0.110 | 0.110 | 0.000 | -0.254 [-0.378, -0.128] * | 0.890 | 32 | 141 |
| a1_bm25 | 0.023 | 0.023 | 0.004 | -0.340 [-0.447, -0.238] * | 0.977 | 0 | 1 |
| a4_rerank | 0.001 | 0.001 | 0.000 | -0.363 [-0.471, -0.257] * | 0.999 | 1,875 | 49 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 0 | 0 |
| c3_same_entity (control) | 0.035 | 0.035 | 0.015 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.000 | 0.000 | 0.000 | — | — | 16 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · PRECEDENT · 100,000

Primary metric `ndcg_at_10`. Reporting split: 67 answerable cases from 67 independent seeds. The class has 104 seeds usable at this rung; the protocol's floor is 150.

Decision: **a7_template_signature** †. MDD for a7_template_signature against a2_dense: 0.170.

**Underpowered: minimum detectable difference = 0.170.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a7_template_signature at 0.030: c3_same_entity 0.002 (flags at 0.027, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.000 (flags at 0.027, `shortcut_check.time_proximity_flag_ratio` = 0.9).

S3: contaminated at this rung: severity 0.961, template_id 0.970, host_name 0.948, against 0.439 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 19 of 67 reporting cases hold an attack-only token (`wpscan` in 6, `su` in 4, `jward` in 2, `10.229.2.216` in 1, `10.35.33.111` in 1, `10.70.33.202` in 1, `172.26.240.200` in 1, `172.27.181.218` in 1, and 3 more terms). Without them: 48 cases from 48 seeds, led by a7_template_signature.

| Arm | ndcg_at_10 (per seed) | ndcg_at_10 (per query) | ndcg_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a7_template_signature | 0.365 | 0.365 | 0.239 | leader | 0.635 | 142 | 0 |
| a2_dense | 0.054 | 0.054 | 0.001 | -0.311 [-0.429, -0.194] * | 0.946 | 47 | 1,464 |
| a1_bm25 | 0.016 | 0.016 | 0.003 | -0.349 [-0.456, -0.245] * | 0.984 | 16 | 7 |
| a3_hybrid | 0.015 | 0.015 | 0.000 | -0.350 [-0.465, -0.235] * | 0.985 | 32 | 1,467 |
| a4_rerank | 0.001 | 0.001 | 0.000 | -0.364 [-0.472, -0.256] * | 0.999 | 2,078 | 492 |
| c0_oracle (control) | 1.000 | 1.000 | 1.000 | — | — | 16 | 0 |
| c3_same_entity (control) | 0.033 | 0.033 | 0.017 | — | — | 437 | 0 |
| c3_time_proximity (control) | 0.000 | 0.000 | 0.000 | — | — | 375 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## ait_lds · CHAIN · 10,000

Primary metric `step_recall_at_10`. Reporting split: 12 answerable cases from 6 independent seeds. The class has 8 seeds usable at this rung; the protocol's floor is 150.

Decision: tied: a1_bm25, a3_hybrid, a4_rerank (by p95 latency) †‡. MDD for a1_bm25 against a4_rerank: 0.092.

**Underpowered: minimum detectable difference = 0.092.** A true difference smaller than this between the two leading arms would usually be reported as a tie.

Shortcut check (protocol 4.3) on `recall_at_10`, against the best retrieval arm a4_rerank at 0.021: c3_same_entity 0.024 (flags at 0.019, `shortcut_check.same_entity_flag_ratio` = 0.9); c3_time_proximity 0.035 (flags at 0.019, `shortcut_check.time_proximity_flag_ratio` = 0.9).

**Shortcut-solvable: c3_same_entity reaches recall_at_10 0.024, at least 90% of a4_rerank's 0.021 (`shortcut_check.same_entity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

**Shortcut-solvable: c3_time_proximity reaches recall_at_10 0.035, at least 90% of a4_rerank's 0.021 (`shortcut_check.time_proximity_flag_ratio` = 0.9).** The class can be answered here without retrieval.

S3: contaminated at this rung: severity 0.835, template_id 0.897, host_name 0.814, against 0.657 with no field (`shortcut_check.single_field_accuracy_flag` = 0.7).

S4: 12 of 12 reporting cases hold an attack-only token (`and` in 12, `.` in 6, `list` in 6, `intranet.flores.wheeler.biz` in 2, `intranet.smith.santos.com` in 2, `10.229.2.216` in 1, `10.70.33.202` in 1, `172.27.181.218` in 1, and 1 more term). None is left to report without them.

| Arm | step_recall_at_10 (per seed) | step_recall_at_10 (per query) | step_recall_at_10 without S4 (per seed) | Δ vs leader [95% CI] | Oracle gap | p95 latency (ms) | Build (s) |
|---|---|---|---|---|---|---|---|
| a1_bm25 | 0.215 | 0.215 | — | leader | 0.618 | 16 | 1 |
| a4_rerank | 0.208 | 0.208 | — | -0.007 [-0.062, +0.056] | 0.625 | 3,984 | 49 |
| a3_hybrid | 0.188 | 0.188 | — | -0.028 [-0.090, +0.028] | 0.646 | 219 | 49 |
| a2_dense | 0.104 | 0.104 | — | -0.111 [-0.174, -0.035] * | 0.729 | 219 | 49 |
| c0_oracle (control) | 0.833 | 0.833 | — | — | — | 0 | 0 |
| c3_time_proximity (control) | 0.222 | 0.222 | — | — | — | 344 | 0 |
| c3_same_entity (control) | 0.153 | 0.153 | — | — | — | 16 | 0 |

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
| a4_rerank | 0.160 | 0.160 | 0.076 | leader | 0.674 | 3,969 | 492 |
| a1_bm25 | 0.132 | 0.132 | 0.201 | -0.028 [-0.083, +0.028] | 0.701 | 16 | 6 |
| a2_dense | 0.056 | 0.056 | 0.021 | -0.104 [-0.146, -0.056] * | 0.778 | 438 | 489 |
| a3_hybrid | 0.056 | 0.056 | 0.021 | -0.104 [-0.146, -0.056] * | 0.778 | 406 | 492 |
| c0_oracle (control) | 0.833 | 0.833 | 0.833 | — | — | 16 | 0 |
| c3_time_proximity (control) | 0.201 | 0.201 | 0.208 | — | — | 360 | 0 |
| c3_same_entity (control) | 0.153 | 0.153 | 0.194 | — | — | 188 | 0 |

`*` significant after Holm-Bonferroni within the cell. Controls are marked (control).

## Against `ait_lds_mode_r.md`

The five lookups whose gold is not what their text asks for (`docs/QUERY-REVIEW-2026-09-24.md`) are left out. PL-0164 is on the tuning split, so it never reached a reporting table; the other four leave POINT_LOOKUP at 1k (12 to 11 cases, PL-0022) and at 10k and 100k (99 to 95). Selection is not redone: PL-0164 still took part in choosing each arm's configuration.

- POINT_LOOKUP: no winner or conclusion changes. 1k stays tied a1_bm25, a3_hybrid, a4_rerank (a3 leads 0.740, was 0.762); 10k stays tied a1_bm25, a4_rerank (a4 0.572, was 0.565); 100k a4_rerank still wins (0.596, was 0.586) and every difference that was significant still is.
- PRECEDENT: no change; none of the five is a PRECEDENT query, and both cells are identical (A7 wins 10k and 100k).
- CHAIN: no change; both cells are identical (tied, shortcut-solvable).
