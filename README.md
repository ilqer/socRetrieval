# Retrieval bake-off for SOC log triage

The pipeline is fixed: `EDR/NDR/SIEM -> SOAR -> [retrieval layer] -> LLM -> structured verdict`.
Only the bracketed box varies. This repository measures which retrieval architecture wins, at which
corpus scale (1k / 10k / 100k), for which query class (point lookup, precedent, attack chain), at
what latency and token cost.

Seven retrieval arms and four controls sit behind one interface so that they are mechanically
comparable. Three run modes: retrieval only (no generator), end to end, and oracle evidence.

## Documents

| File | What it holds |
|---|---|
| `docs/ARCHITECTURE.md` | The contract: layers, ports, data contracts, wiring, naming, testing |
| `docs/BUILD-PLAN.md` | The phased build order, each phase ending at a checkable gate |
| `config/protocol.toml` | Every frozen protocol constant, with its provenance |
| `config/corpora.toml` | The corpus manifest: versions, checksums, licences, sizes |

`config/protocol.toml` is the single machine-readable copy of every shared constant. Nothing in
`src/` redeclares a value that lives there.

## Getting started

```bash
uv sync --all-groups
uv run bakeoff config show
```

## Checks

```bash
uv run ruff check && uv run mypy && uv run lint-imports && uv run pytest
```

The dependency rule (inner layers know nothing about outer ones) is enforced by `lint-imports`
rather than by convention.

## Building corpus rungs

```bash
uv run bakeoff corpus build  --corpus fixture --data-root tests/fixtures --store-root <dir> --rungs 12,24,36
uv run bakeoff corpus verify --corpus fixture --data-root tests/fixtures --store-root <dir> --rungs 12,24,36
uv run bakeoff corpus fetch  --corpus lanl_cyber1 --data-root <dir>
```

Each command refuses to run without an existing data root. `--template-mining none` builds the
without-Drain3 arm of the ablation into the same store under a different slice identity.

## Ground truth

```bash
Q=tests/fixtures/queries/fixture_queries.jsonl
uv run bakeoff corpus build  --corpus fixture --data-root tests/fixtures --store-root <dir> --rungs 12,24,36 --queries $Q
uv run bakeoff gold validate --corpus fixture --data-root tests/fixtures --store-root <dir> --rungs 12,24,36 --queries $Q \
    --minimum-cases-per-class 1 --minimum-null-cases-per-class 1 --minimum-answerable-malicious-cases-per-class 0
uv run bakeoff gold split    --queries $Q --output <split.json>      # drawn once, never redrawn
```

`corpus build --queries` pins every query's bedrock into the smallest rung it is used at.
`gold validate` exits 1 and names each violated rule; without the `--minimum-*` flags it demands
the protocol's counts, which a ten-query fixture cannot meet. Each flag takes `N` for every class
or `CLASS=N` for one class and may be repeated; `--null-case-share-target` takes the same forms.
Pass `--split` to check a split file against the queries too. See ARCHITECTURE.md section 18 for
the schema and the rules.

## Mode R: sweeps and the decision tables

```bash
S=ground_truth/ait_lds_split.json; Q=ground_truth/ait_lds_queries.jsonl
uv run bakeoff run sweep --corpus ait_lds --data-root <dir> --queries $Q --split $S \
    --plan config/sweeps/ait_lds_mode_r.toml --report --json > selection.json
uv run bakeoff run sweep ... --report --selection selection.json   # report again, no reselection
uv run bakeoff run sweep ... --report --json --resume-from <runs>/<run id>.progress.jsonl
uv run bakeoff gold shortcuts --corpus ait_lds --data-root <dir> --queries $Q --output shortcuts.json
uv run bakeoff report tables --run-directory <runs>/<run id> --queries $Q \
    --shortcut-check shortcuts.json --output tables.md
```

Selection reads the tuning split and reporting reads the other, once, for the configurations
selection closed on. Every configuration measured is appended to `<run id>.progress.jsonl` beside
the run. After a crash or a hang, `--resume-from` reuses each tuning measurement on that trail
whose configuration, cell, split side and queries are unchanged, so selection closes on the same
winners without measuring them again; reporting is measured again, since the trail keeps no
per-query values. A reported run holds `retrieval/` (the means) and `per_query/` (each query's
value, which the paired tests read). `report tables` decides each cell among the retrieval arms
(paired bootstrap or exact McNemar, Holm within the cell), lists the controls beside them, and
marks a cell underpowered, with its minimum detectable difference, when the class has fewer seeds
than the protocol's floor.

`gold shortcuts` takes the two shortcut checks that rank nothing (protocol 4.3) on the stored
rungs, in seconds and on the CPU: S3, how well each normalised field alone predicts the attack
label on the latest 20% of a rung, and S4, which queries' text holds a term that only
attack-labelled events of the rung hold. `report tables` requires its file: it lists the
contaminated fields per rung and reports every cell with and without the cases that leak.

## Mode E: verdicts

```bash
uv run bakeoff run verdicts --corpus ait_lds --data-root <dir> --queries $Q --split $S \
    --plan config/sweeps/ait_lds_mode_r.toml --selection selection.json \
    --generator local-server --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B \
    --cases-per-cell 40
uv run bakeoff run verdicts ... --plan config/sweeps/ait_lds_mode_e.toml   # A5, A6: no selection
uv run bakeoff report verdicts --run-directory <mode-R arms run> --run-directory <A0/A5/A6 run>     --queries $Q --output verdicts.md
```

`local-server` speaks the OpenAI-compatible chat endpoint (llama.cpp, Ollama, LM Studio, vLLM) at
`--server-url` or `BAKEOFF_LOCAL_SERVER_URL` (default `http://127.0.0.1:8080`). A5 and A6 run their
agent loop on the server `BAKEOFF_LOCAL_SERVER_URL` names, never `--server-url`, so set the variable
whenever the server is not on the default port. Ollama serves a 4,096-token context unless told
otherwise and cuts longer prompts silently: serve the model from a Modelfile with
`PARAMETER num_ctx 32768` under the name the plans use. `manual-transcript --transcript-directory <dir>` writes each case's
prompt to `<dir>/prompts/batch-NNN.md` and exits 3; paste each reply into
`<dir>/responses/batch-NNN.json` under its case id and run again. Verdict tables land in the run's
`verdict/` directory, each case's outcome in `verdict_per_case/`. `report verdicts` pools the runs that
share a cell and decides it among the A arms on false negatives (exact McNemar on each attack case,
Holm within the cell); runs pool only when they answered the same cases with the same generator and
prompt.

`--prompt-template` chooses the verdict prompt's wording, `verdict-prompt-v2` unless named:
`verdict-prompt-v3` asks for the rationale, the citations and the answer before the confidence and
the classification, and says to write them in that order; `verdict-prompt-v4` adds a triage
definition of malicious. The id enters every row's config hash, so two wordings never pool and a
trail kept in one is never reused in the other. A0's `prompt_overhead_tokens` (480) was measured
at v2; v3 adds 14 Qwen3 tokens and v4 adds 94, so plan A0 with the overhead of the wording it reads.
`--verdict-stages 2` puts each case to the served model twice: first for one line on what each
event it would cite shows, then for the verdict, with those notes after the events. Its model is
recorded as `... verdict_stages=2 notes=event-notes-v1`, so it never pools with one-call runs, and
a case's tokens and GPU seconds count both calls. The notes lengthen the verdict prompt, which
A0's window does not budget for; the manual transcript path takes one stage only.
`--malicious-probability` asks the served model for its token log probabilities (`logprobs`,
`top_logprobs` 5; Ollama returns them on `/v1/chat/completions` since 0.12.11) and records in
`verdict_per_case/malicious_probability` how likely it held `malicious` against `benign` at the
first token of its label. The column is null wherever the server gave none, and no verdict, rate or
other column reads it.

```bash
uv run bakeoff run controls --corpus ait_lds --data-root <dir> --queries $Q --split $S \
    --plan config/sweeps/ait_lds_controls_1k.toml --cases-per-cell 40   # C1, C2: CPU, seconds
```

`run controls` answers the same cases with C1 (the classical detector, `--all-extras`) and C2 (the
rules floor) and writes the same `verdict/` and `verdict_per_case/` tables, with no generator and
no selection. Each case is judged by a forest fitted only on the windows before it, never on a
window a reporting query is anchored in. It prints C1's shortcut check and C2's alert count.

## Running the full study

This section is for running every measurement in `results/` again on one GPU machine. The reported
runs used a Windows 11 desktop with an RTX 5070 Ti (16 GB); the times below are from that machine.

**You need**
- An NVIDIA GPU with 16 GB of memory and a current driver. The embedding and reranker arms refuse
  to fall back to the CPU (`scripts/windows/gpu_preflight.py` checks this before a run).
- Python 3.12 with [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com) 0.12.11 or
  newer to serve the language models.
- About 10 GB of free disk for the corpus, the rungs, the indexes and the runs, plus room for the
  models (the three Ollama models and the Hugging Face models, roughly 40 GB).

**Set up**

```bash
uv sync --all-groups --all-extras        # torch comes from the CUDA 13.0 index on Windows and Linux
uv run --no-sync python scripts/windows/gpu_preflight.py   # must print the GPU name and "matmul ok True"
```

After the first sync, always use `uv run --no-sync`: a plain `uv run` syncs without the extras and
removes torch. On Windows, Smart App Control can block unsigned executables such as `bakeoff.exe`
and `lint-imports.exe`; the scripts therefore call the CLI as
`python -c "import sys; from bakeoff.entrypoints.cli import main; sys.exit(main())"`.

**Language models.** Ollama's default 4,096-token context silently cuts long prompts, so serve each
model from the Modelfiles in `config/ollama/`, under the names the plans use:

```bash
ollama pull qwen3:8b && ollama create qwen3-8b -f config/ollama/qwen3-8b-32k.Modelfile
ollama pull qwen3.5:9b && ollama create qwen3.5-9b -f config/ollama/qwen3.5-9b-32k.Modelfile
ollama pull qwen3:14b && ollama create qwen3-14b -f config/ollama/qwen3-14b-16k.Modelfile
ollama show qwen3-8b --parameters        # must show num_ctx 32768
```

The embedding and reranker models (Qwen3-Embedding, Qwen3-Reranker) download from Hugging Face on
first use. Unload the Ollama model before a retrieval sweep: both do not fit on a 16 GB card at once.

**Run order.** `D` is the data root, `Q=ground_truth/ait_lds_queries.jsonl`,
`S=ground_truth/ait_lds_split.json`, and `IN="--corpus ait_lds --data-root $D --queries $Q --split $S"`.

| # | What | Command | Time |
|---|---|---|---|
| 1 | Download AIT-LDS, check digests | `scripts/windows/fetch_ait.ps1`, then `bakeoff corpus fetch --corpus ait_lds --data-root $D` | network |
| 2 | Build the 1k / 10k / 100k rungs | `bakeoff corpus build --corpus ait_lds --data-root $D --queries $Q` | 13 min |
| 3 | Validate the ground truth | `bakeoff gold validate ... --split $S` with the floors in `scripts/windows/run_pipeline.ps1` | seconds |
| 4 | Embedding model at 1k | `bakeoff run sweep $IN --report --json --plan config/sweeps/ait_lds_embedding_model_1k.toml` | 4 min |
| 5 | Retrieval sweep 1k, then 10k / 100k | `bakeoff run sweep $IN --report --json --plan config/sweeps/ait_lds_mode_r_1k.toml`, then `.../ait_lds_mode_r.toml` | 2 min, 2.5-3 h |
| 6 | Verdicts on the retrieval arms' evidence | `bakeoff run verdicts $IN --plan <plan> --selection <step 5 json> ...` (see Mode E) | 3 min, 1.5 h |
| 7 | Verdicts for whole-sample and agent arms | `bakeoff run verdicts $IN --plan config/sweeps/ait_lds_mode_e_1k.toml`, then `ait_lds_mode_e.toml` | 10 min, 2 h |
| 8 | Classical and rules baselines | `bakeoff run controls $IN --plan config/sweeps/ait_lds_controls_1k.toml` (CPU) | seconds |
| 9 | Verdict step on the oracle's evidence | select with `ait_lds_oracle_mode_e_10k.toml`, then one `run verdicts` per model and prompt | 6-30 min each |
| 10 | Embedding size and extended sweep at 10k | `run sweep` with `ait_lds_embedding_model_10k.toml`, `ait_lds_mode_r_extended.toml` | 1 h, 5-6 h |

`scripts/windows/run_pipeline.ps1` (steps 1-5) and `scripts/windows/mode_e.ps1` (steps 6-10) are
the exact scripts behind the reported runs, with every flag, the Ollama handling and resume after a
failed verdict step (`--resume-from <generation trail>`). They expect the data root at
`$HOME\bakeoff-data` and the environment at `$HOME\.venvs\socRetrieval`; change the paths at the
top of each script for another machine. `keep_awake.ps1` stops Windows sleeping during a long run.

**Reports.** Every run writes under `<data root>/runs/run-<UTC time>/`. The tables in `results/`
come from `bakeoff report tables` (retrieval, with `--shortcut-check`), `bakeoff report verdicts`
(end to end) and `bakeoff report verdict-steps` (verdict-step variants), each over the run
directories named at the top of the result file.

## Data

Corpora are **not** stored in this repository and are not downloaded by the test suite. The whole
suite runs against the small committed fixtures in `tests/fixtures/`, with no corpus present.
`bakeoff corpus fetch` refuses to run without an explicit data root that already exists, supplied
by `--data-root` or `BAKEOFF_DATA_ROOT`.
