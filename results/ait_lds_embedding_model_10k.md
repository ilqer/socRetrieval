# Embedding model at 10k

Run `run-20260924T215825Z` (step 33). A2 alone, at the 10,000-event rung, with the embedding model and the query instruction prefix swept on the tuning split; every other A2 option is held at the protocol's rendering (`config/sweeps/ait_lds_embedding_model_10k.toml`), not at what run 19's wider sweep chose. `report tables` needs two retrieval arms in a cell, so this table is written from the run's log and compared by hand with A2 in run 19 (`run-20260924T140155Z`, Qwen3-Embedding-0.6B), on the same reporting split.

## Tuning split

| Class | Metric | 0.6B, prefix | 0.6B, no prefix | 4B, prefix | 4B, no prefix | Chosen |
|---|---|---|---|---|---|---|
| POINT_LOOKUP | mrr | 0.284 | 0.228 | 0.283 | 0.176 | 0.6B, prefix |
| PRECEDENT | ndcg_at_10 | 0.046 | 0.080 | 0.052 | 0.107 | 4B, no prefix |

## Reporting split

| Class | Metric | A2 in run 19 (0.6B) | A2 in run 33 (chosen model) | Leader in run 19 |
|---|---|---|---|---|
| POINT_LOOKUP | mrr | 0.189 | 0.209 (0.6B) | a4_rerank 0.565 |
| PRECEDENT | ndcg_at_10 | 0.139 | 0.168 (4B) | a7_template_signature 0.364 |

The two A2 rows differ in more than the model (run 19 chose chunking, rendering and prefix over its full sweep), so the difference between them is not tested. The 4B model does not beat the 0.6B model on POINT_LOOKUP. On PRECEDENT it lifts A2 a little, and A2 stays far below A7.

## Cost

Embedding the 10k rung took 61 s with the 0.6B model and 4,142 s with the 4B model. At full precision the 4B model needs about 16 GB, which does not fit the 16 GB card next to the other buffers; about 7 GB spilled into system memory and the GPU ran at about 67 W. Half precision would be needed to use it on this card.
