# Mode-E decision tables

Runs: `run-20260924T122728Z`, `run-20260924T200505Z`, `run-20260924T172041Z`, `run-20260924T164733Z`, `run-20260924T181414Z`, `run-20260924T172044Z`. Each arm's verdicts come from the configuration its mode-R selection closed on, or, for an arm with no ranked list (A0, A5, A6), the one configuration its plan offers; each cell section names the generator and prompt its arms were put to.

**Every difference below is in false-negative rate (FN rate), and lower is better.** An attack case is a false negative when its verdict did not come back malicious: an attack answered benign, abstained on or met with an unreadable reply was not escalated (protocol 4.8, `metrics.primary_ranking_metric`).

Within each cell, arms are compared pairwise on each attack case's false-negative outcome, counting seeds rather than paraphrases: exact McNemar, Holm-Bonferroni across the cell's arms, alpha = 0.05 (protocol 4.6). An arm wins only by beating every other arm; otherwise the cell lists the tied set, ordered by tokens per case and then p95 latency. Controls (C0 oracle, C1 classical detector, C2 rules floor, C3 shortcuts) are shown beside the arms and never compete. The minimum detectable difference (MDD) is in FN rate, for the leader against the runner-up, at 80% power (protocol 4.4).

FN rates count each attack seed once, as the paired test does, so the leader is the arm with the lowest seed FN rate, and Δ is the arm's seed FN rate minus the leader's: positive is attacks the leader escalated and the arm let through. The oracle gap is the arm's seed FN rate minus C0's, the generator's own when shown exactly the gold events. The FN rate over cases, as the verdict table holds it, is shown beside it, and so are the table's other rates: missed as benign over attacks (the misses answered benign rather than abstained on), FP rate over the cases that are not attacks, unreadable replies and gated correctness over every case. Tokens per case (input plus output) and p95 latency are the verdict generation's alone: retrieval is not in them, so neither are the model calls an agent arm (A5, A6) makes while it searches.

## Decision table

| Class | 1,000 | 10,000 | 100,000 |
|---|---|---|---|
| POINT_LOOKUP | tied: a1_bm25, a3_hybrid, a2_dense, a4_rerank, a0_long_context, a6_agent_bm25, a5_text_to_query (by tokens per case) † | tied: a2_dense, a3_hybrid, a1_bm25, a4_rerank, a6_agent_bm25, a5_text_to_query (by tokens per case) † | tied: a2_dense, a3_hybrid, a1_bm25, a4_rerank, a6_agent_bm25, a5_text_to_query (by tokens per case) † |
| PRECEDENT | not measured | tied: a1_bm25, a3_hybrid, a2_dense, a4_rerank, a6_agent_bm25, a5_text_to_query (by tokens per case) † | tied: a1_bm25, a4_rerank, a2_dense, a3_hybrid, a6_agent_bm25, a5_text_to_query (by tokens per case) † |

† underpowered: fewer independent attack seeds were put to the generator in this cell than the protocol's floor for answerable malicious cases (`ground_truth.answerable_malicious_cases_minimum`); the cell section gives its MDD.

## ait_lds · POINT_LOOKUP · 1,000

Generator `local-server:qwen3-8b reasoning_effort=none`, prompt `verdict-prompt-v2`. 16 cases answered, 10 of them attacks from 10 independent seeds; the protocol's floor is 100 attack seeds.

Decision: tied: a1_bm25, a3_hybrid, a2_dense, a4_rerank, a0_long_context, a6_agent_bm25, a5_text_to_query (by tokens per case) †. MDD for a4_rerank against a2_dense: 0.280.

**Underpowered: minimum detectable difference = 0.280.** A true difference in FN rate smaller than this between the two leading arms would usually be reported as a tie.

| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| a4_rerank | 0.700 | 0.700 | leader | -0.100 | 0.700 | 0.000 | 0.062 | 0.250 | 1,497 | 2,875 |
| a2_dense | 0.800 | 0.800 | +0.100 | +0.000 | 0.800 | 0.167 | 0.000 | 0.188 | 1,398 | 1,860 |
| a3_hybrid | 0.800 | 0.800 | +0.100 | +0.000 | 0.800 | 0.167 | 0.000 | 0.188 | 1,394 | 2,110 |
| a5_text_to_query | 0.800 | 0.800 | +0.100 | +0.000 | 0.200 | 0.167 | 0.000 | 0.312 | 160,753 | 2,325 |
| a0_long_context | 0.900 | 0.900 | +0.200 | +0.100 | 0.900 | 0.167 | 0.000 | 0.125 | 16,931 | 9,047 |
| a1_bm25 | 0.900 | 0.900 | +0.200 | +0.100 | 0.900 | 0.167 | 0.000 | 0.188 | 1,350 | 3,312 |
| a6_agent_bm25 | 1.000 | 1.000 | +0.300 | +0.200 | 0.800 | 0.167 | 0.062 | 0.062 | 55,257 | 2,994 |
| c0_oracle (control) | 0.800 | 0.800 | — | — | 0.800 | 0.000 | 0.000 | 0.500 | 944 | 1,719 |
| c3_same_entity (control) | 0.800 | 0.800 | — | — | 0.600 | 0.000 | 0.062 | 0.312 | 1,536 | 2,266 |
| c3_time_proximity (control) | 0.900 | 0.900 | — | — | 0.600 | 0.000 | 0.062 | 0.188 | 1,492 | 2,375 |
| c1_classical (control) | 1.000 | 1.000 | — | — | 1.000 | 0.167 | 0.000 | 0.000 | 0 | 4 |
| c2_rules_floor (control) | 1.000 | 1.000 | — | — | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |

`*` significant after Holm-Bonferroni within the cell. FN rate, Δ and oracle gap: lower is better. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 10,000

Generator `local-server:qwen3-8b reasoning_effort=none`, prompt `verdict-prompt-v2`. 40 cases answered, 26 of them attacks from 26 independent seeds; the protocol's floor is 100 attack seeds.

Decision: tied: a2_dense, a3_hybrid, a1_bm25, a4_rerank, a6_agent_bm25, a5_text_to_query (by tokens per case) †. MDD for a6_agent_bm25 against a4_rerank: 0.189.

**Underpowered: minimum detectable difference = 0.189.** A true difference in FN rate smaller than this between the two leading arms would usually be reported as a tie.

| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| a6_agent_bm25 | 0.808 | 0.808 | leader | +0.038 | 0.538 | 0.071 | 0.025 | 0.200 | 71,953 | 2,377 |
| a4_rerank | 0.846 | 0.846 | +0.038 | +0.077 | 0.846 | 0.071 | 0.025 | 0.200 | 1,523 | 2,279 |
| a2_dense | 0.923 | 0.923 | +0.115 | +0.154 | 0.808 | 0.071 | 0.075 | 0.150 | 947 | 1,974 |
| a5_text_to_query | 0.923 | 0.923 | +0.115 | +0.154 | 0.308 | 0.000 | 0.000 | 0.325 | 276,131 | 2,256 |
| a1_bm25 | 0.962 | 0.962 | +0.154 | +0.192 | 0.615 | 0.071 | 0.075 | 0.125 | 1,408 | 2,334 |
| a3_hybrid | 0.962 | 0.962 | +0.154 | +0.192 | 0.808 | 0.071 | 0.025 | 0.150 | 1,394 | 2,007 |
| c0_oracle (control) | 0.769 | 0.769 | — | — | 0.769 | 0.000 | 0.000 | 0.475 | 1,100 | 2,236 |
| c3_same_entity (control) | 0.962 | 0.962 | — | — | 0.731 | 0.000 | 0.100 | 0.125 | 1,572 | 2,643 |
| c1_classical (control) | 1.000 | 1.000 | — | — | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 3 |
| c2_rules_floor (control) | 1.000 | 1.000 | — | — | 1.000 | 0.071 | 0.000 | 0.000 | 0 | 0 |
| c3_time_proximity (control) | 1.000 | 1.000 | — | — | 0.769 | 0.000 | 0.125 | 0.175 | 1,508 | 2,581 |

`*` significant after Holm-Bonferroni within the cell. FN rate, Δ and oracle gap: lower is better. Controls are marked (control).

## ait_lds · POINT_LOOKUP · 100,000

Generator `local-server:qwen3-8b reasoning_effort=none`, prompt `verdict-prompt-v2`. 40 cases answered, 26 of them attacks from 26 independent seeds; the protocol's floor is 100 attack seeds.

Decision: tied: a2_dense, a3_hybrid, a1_bm25, a4_rerank, a6_agent_bm25, a5_text_to_query (by tokens per case) †. MDD for a1_bm25 against a4_rerank: 0.290.

**Underpowered: minimum detectable difference = 0.290.** A true difference in FN rate smaller than this between the two leading arms would usually be reported as a tie.

| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| a1_bm25 | 0.769 | 0.769 | leader | +0.038 | 0.538 | 0.143 | 0.075 | 0.250 | 1,460 | 2,222 |
| a4_rerank | 0.808 | 0.808 | +0.038 | +0.077 | 0.808 | 0.214 | 0.025 | 0.175 | 1,517 | 5,443 |
| a5_text_to_query | 0.808 | 0.808 | +0.038 | +0.077 | 0.500 | 0.071 | 0.000 | 0.375 | 136,363 | 2,706 |
| a6_agent_bm25 | 0.808 | 0.808 | +0.038 | +0.077 | 0.615 | 0.143 | 0.075 | 0.225 | 132,080 | 2,305 |
| a2_dense | 0.846 | 0.846 | +0.077 | +0.115 | 0.615 | 0.071 | 0.125 | 0.050 | 949 | 3,229 |
| a3_hybrid | 0.962 | 0.962 | +0.192 | +0.231 | 0.846 | 0.214 | 0.025 | 0.100 | 1,393 | 7,611 |
| c0_oracle (control) | 0.731 | 0.731 | — | — | 0.731 | 0.000 | 0.000 | 0.450 | 1,092 | 2,308 |
| c1_classical (control) | 0.885 | 0.885 | — | — | 0.885 | 0.071 | 0.000 | 0.000 | 0 | 3 |
| c3_same_entity (control) | 0.923 | 0.923 | — | — | 0.731 | 0.000 | 0.050 | 0.175 | 1,560 | 2,630 |
| c3_time_proximity (control) | 0.923 | 0.923 | — | — | 0.731 | 0.000 | 0.150 | 0.175 | 1,516 | 2,734 |
| c2_rules_floor (control) | 1.000 | 1.000 | — | — | 1.000 | 0.071 | 0.000 | 0.000 | 0 | 1 |

`*` significant after Holm-Bonferroni within the cell. FN rate, Δ and oracle gap: lower is better. Controls are marked (control).

## ait_lds · PRECEDENT · 10,000

Generator `local-server:qwen3-8b reasoning_effort=none`, prompt `verdict-prompt-v2`. 40 cases answered, 37 of them attacks from 37 independent seeds; the protocol's floor is 100 attack seeds.

Decision: tied: a1_bm25, a3_hybrid, a2_dense, a4_rerank, a6_agent_bm25, a5_text_to_query (by tokens per case) †. MDD for a1_bm25 against a6_agent_bm25: 0.154.

**Underpowered: minimum detectable difference = 0.154.** A true difference in FN rate smaller than this between the two leading arms would usually be reported as a tie.

| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| a1_bm25 | 0.865 | 0.865 | leader | +0.135 | 0.865 | 0.000 | 0.025 | 0.100 | 2,694 | 3,696 |
| a6_agent_bm25 | 0.865 | 0.865 | +0.000 | +0.135 | 0.703 | 0.000 | 0.050 | 0.000 | 61,604 | 2,499 |
| a4_rerank | 0.892 | 0.892 | +0.027 | +0.162 | 0.892 | 0.333 | 0.000 | 0.100 | 2,846 | 4,022 |
| a3_hybrid | 0.919 | 0.919 | +0.054 | +0.189 | 0.892 | 0.000 | 0.025 | 0.125 | 2,771 | 3,704 |
| a2_dense | 0.946 | 0.946 | +0.081 | +0.216 | 0.919 | 0.000 | 0.025 | 0.050 | 2,842 | 3,734 |
| a5_text_to_query | 1.000 | 1.000 | +0.135 | +0.270 | 0.162 | 0.000 | 0.000 | 0.075 | 575,835 | 2,158 |
| c0_oracle (control) | 0.730 | 0.730 | — | — | 0.730 | 0.000 | 0.000 | 0.100 | 2,573 | 3,331 |
| c1_classical (control) | 0.892 | 0.892 | — | — | 0.892 | 0.000 | 0.000 | 0.000 | 0 | 3 |
| c3_same_entity (control) | 0.919 | 0.919 | — | — | 0.865 | 0.000 | 0.000 | 0.125 | 2,721 | 4,193 |
| c3_time_proximity (control) | 0.946 | 0.946 | — | — | 0.946 | 0.000 | 0.050 | 0.075 | 2,726 | 4,053 |
| c2_rules_floor (control) | 1.000 | 1.000 | — | — | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |

`*` significant after Holm-Bonferroni within the cell. FN rate, Δ and oracle gap: lower is better. Controls are marked (control).

## ait_lds · PRECEDENT · 100,000

Generator `local-server:qwen3-8b reasoning_effort=none`, prompt `verdict-prompt-v2`. 40 cases answered, 37 of them attacks from 37 independent seeds; the protocol's floor is 100 attack seeds.

Decision: tied: a1_bm25, a4_rerank, a2_dense, a3_hybrid, a6_agent_bm25, a5_text_to_query (by tokens per case) †. MDD for a4_rerank against a1_bm25: 0.127.

**Underpowered: minimum detectable difference = 0.127.** A true difference in FN rate smaller than this between the two leading arms would usually be reported as a tie.

| Arm | FN rate (per seed) | FN rate (per case) | Δ vs leader | Oracle gap | Missed as benign | FP rate | Unreadable replies | Gated correctness | Tokens per case | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| a4_rerank | 0.892 | 0.892 | leader | +0.108 | 0.892 | 0.000 | 0.000 | 0.050 | 2,756 | 7,711 |
| a1_bm25 | 0.973 | 0.973 | +0.081 | +0.189 | 0.973 | 0.000 | 0.050 | 0.000 | 2,455 | 3,626 |
| a6_agent_bm25 | 0.973 | 0.973 | +0.081 | +0.189 | 0.865 | 0.000 | 0.000 | 0.025 | 99,993 | 2,971 |
| a2_dense | 1.000 | 1.000 | +0.108 | +0.216 | 0.973 | 0.000 | 0.000 | 0.050 | 2,774 | 9,453 |
| a3_hybrid | 1.000 | 1.000 | +0.108 | +0.216 | 1.000 | 0.000 | 0.000 | 0.025 | 2,824 | 10,106 |
| a5_text_to_query | 1.000 | 1.000 | +0.108 | +0.216 | 0.514 | 0.000 | 0.025 | 0.050 | 330,248 | 3,401 |
| c0_oracle (control) | 0.784 | 0.784 | — | — | 0.784 | 0.000 | 0.000 | 0.075 | 2,481 | 3,684 |
| c1_classical (control) | 0.892 | 0.892 | — | — | 0.892 | 0.000 | 0.000 | 0.000 | 0 | 3 |
| c3_same_entity (control) | 0.946 | 0.946 | — | — | 0.919 | 0.000 | 0.000 | 0.075 | 2,736 | 4,058 |
| c2_rules_floor (control) | 1.000 | 1.000 | — | — | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 1 |
| c3_time_proximity (control) | 1.000 | 1.000 | — | — | 0.973 | 0.000 | 0.050 | 0.025 | 2,681 | 4,017 |

`*` significant after Holm-Bonferroni within the cell. FN rate, Δ and oracle gap: lower is better. Controls are marked (control).
