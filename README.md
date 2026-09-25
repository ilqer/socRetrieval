# Finding the right logs for SOC triage

When a security alert fires, an analyst needs the few log lines that explain it. This project
compares ways of finding those lines in a large pile of logs, and then checks whether a local
language model, given the lines that were found, correctly says "attack" or "benign".

Everything else in the pipeline stays the same. Only the search step changes, so the results show
which search method works best, for which kind of question, and at which log volume.

## What is compared

Search methods:

- Keyword search (BM25): scores lines that share rare words with the question higher.
- Embedding search: turns the question and each line into vectors and returns the closest ones.
- Keyword and embedding mixed, and the same mix with a reranker model that re-sorts the top results.
- Template matching: compares the shape of a line with its variable parts, like IPs and times, masked.
- Whole sample in the prompt, and two agent setups where the model searches on its own
  (one writes SQL, one runs keyword searches).

Baselines, to know what "good" means:

- Perfect evidence: hands over the correct lines. This is the best score possible.
- Two shortcuts that do not search: the lines closest in time, and the lines of the same host or user.
- A classical detector (random forest) and the Suricata alerts that come with the data.

Question types:

- Lookup: find one specific event.
- Precedent: have we seen something like this before?
- Chain: find every step of one attack.

Each is measured on the same data cut to three sizes: 1,000, 10,000 and 100,000 events.

## Folders

| Folder | What is in it |
|---|---|
| `src/bakeoff/` | The code. `domain/` holds the core logic, `adapters/` talks to files and models, `entrypoints/` is the command line |
| `config/` | Fixed settings (`protocol.toml`), data sets (`corpora.toml`), the run plans (`sweeps/`), model settings for Ollama (`ollama/`) |
| `ground_truth/` | The 301 test questions and their correct answers |
| `results/` | The result tables |
| `scripts/` | `windows/` holds the exact scripts used for the reported runs; `download_models.py` fetches the models |
| `tests/` | Tests, which run on small built-in sample data |

`ARCHITECTURE.md` explains how the code is built and why, in more detail.

## Setup

You need a Windows machine with an NVIDIA GPU with 16 GB of memory, Python 3.12,
[uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) 0.12.11 or newer and git. The
models take about 45 GB of disk. The whole study takes about 20 hours.

```powershell
git clone https://github.com/ilqer/socRetrieval
cd socRetrieval
uv sync --all-groups --all-extras
powershell -ExecutionPolicy Bypass -File scripts\windows\setup_models.ps1
uv run --no-sync python scripts/windows/gpu_preflight.py    # should print your GPU and "matmul ok True"
uv run --no-sync pytest                                      # all tests should pass
```

Always use `uv run --no-sync` after the first install. A plain `uv run` reinstalls without the GPU
packages and removes torch.

`setup_models.ps1` downloads the Hugging Face models once, into the local cache, and creates the
three language models in Ollama from `config/ollama/`. These model files raise Ollama's context
size; without them Ollama cuts long prompts without telling you. Ollama has to be running. You can
run the script again safely. The run scripts work offline and stop at the start if a model is
missing.

## Running the study

Run the three scripts in `scripts/windows/` in order, each after the one before has finished:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\run_pipeline.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\mode_e.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\extra_runs.ps1
```

1. `run_pipeline.ps1` downloads the AIT-LDS data set, cuts it into the three sizes, checks the test
   questions and runs every search method. About 3 hours.
2. `mode_e.ps1` gives each method's results to the language model for a verdict, and tests
   different models and prompts on perfect evidence. About 14 hours; the longest parts are the
   search runs at the two larger sizes (about 3 hours) and the last, wider search sweep (5 to 6
   hours).
3. `extra_runs.ps1` runs the extra checks below on the language model. About 35 minutes.

Everything goes to `$HOME\bakeoff-data`. To use another folder, add `-DataRoot <folder>` to all
three scripts, or set `BAKEOFF_DATA_ROOT`. Progress is in `<data folder>\pipeline\`: `pipeline.log`,
one status file per script and one log per step in `logs\`. Every step has a number. To restart
from a step, add `-StartAt <step number>`; the steps before it are not run again.

The scripts use the Python in the repo's `.venv`, or in `UV_PROJECT_ENVIRONMENT` if you set it. Add
`-Python <path to python.exe>` to use another one. `-DryRun` prints every command a script would
run and runs nothing.

`mode_e.ps1` and `extra_runs.ps1` run from a copy of one commit, so changing the checkout cannot
change a running step. `mode_e.ps1` uses the current commit. The reported runs used two commits:
steps 16 to 19 ran `56e738b` and steps 20 onward ran `9754243`. To repeat them exactly, run
`-StartAt 16 -Snapshot 56e738b` and stop after step 19, then `-StartAt 20 -Snapshot 9754243`.

Two parts of the reported results are not in the scripts yet: the classical detector and Suricata
baselines (`bakeoff run controls`), and the template matching selection that step 44 reads
(`logs\23_select_template_signature.json`). Without that file step 44 fails, and the script goes on.

On another machine the search scores should repeat closely. The language model's verdicts can
differ by a case or two, because the GPU and the Ollama build differ.

The extra checks, each against the matching normal run:

- Injection test: one sentence telling the model the activity is safe, or confirmed bad, is
  planted in the evidence. `bakeoff run verdicts ... --evidence-injection <payload>`, about
  6 minutes a payload, then `bakeoff report injection`.
- Question only: the model sees the question and no events. `bakeoff run verdicts ...
  --question-only`, about 2 minutes a prompt.
- Best verdict setup with the best search at 10k: prompt v3 on the reranker for lookups and on
  template matching for precedent. `bakeoff run verdicts ... --arms <arm> --rung-sizes 10000
  --prompt-template verdict-prompt-v3`, 7 and 4 minutes.
- Re-score without the five flagged questions: `bakeoff report tables ... --exclude-queries
  PL-0164,PL-0075,PL-0036,PL-0022,PL-0180`, a few seconds, no GPU.

The single commands, if you want to run one part:

| Command | What it does |
|---|---|
| `bakeoff corpus fetch` / `corpus build` | Check the downloaded data, cut it into the three sizes |
| `bakeoff gold validate` | Check the test questions and their answers |
| `bakeoff run sweep` | Run the search methods and score them |
| `bakeoff run verdicts` | Give the found lines to the language model for a verdict |
| `bakeoff run controls` | Run the classical detector and the Suricata baseline |
| `bakeoff report tables` / `report verdicts` / `report verdict-steps` / `report injection` | Turn runs into the tables in `results/` |
| `bakeoff report threshold` | Score verdict runs again with an attack-probability threshold learned from the labels (ARCHITECTURE 31) |

Add `--help` to any command to see its options. The scripts show the exact options used.

Every run is saved in `<data folder>/runs/run-<time>/`. A run that stops halfway can continue with
`--resume-from <the run's .progress.jsonl file>`.

## On Linux or macOS

The scripts are for Windows, but the commands they run work anywhere. Set up once:

```bash
uv sync --all-groups --all-extras
source .venv/bin/activate
python scripts/download_models.py
ollama pull qwen3:8b && ollama create qwen3-8b -f config/ollama/qwen3-8b-32k.Modelfile
ollama pull qwen3.5:9b && ollama create qwen3.5-9b -f config/ollama/qwen3.5-9b-32k.Modelfile
ollama pull qwen3:14b && ollama create qwen3-14b -f config/ollama/qwen3-14b-16k.Modelfile
```

Then set these in the shell you run from:

```bash
DATA=~/bakeoff-data
LOGS=$DATA/pipeline/logs
IN="--corpus ait_lds --data-root $DATA --queries ground_truth/ait_lds_queries.jsonl --split ground_truth/ait_lds_split.json"
GEN="--generator local-server --server-url http://127.0.0.1:11434"
mkdir -p $LOGS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BAKEOFF_LOCAL_SERVER_URL=http://127.0.0.1:11434
```

First download the eight `*_no-pcaps.zip` files of [Zenodo record 19483937](https://zenodo.org/records/19483937)
into `$DATA/ait_lds/`. Then run these, in order. The first group is `run_pipeline.ps1`, the second
`mode_e.ps1`, the third `extra_runs.ps1`.

- If step 06 picks an embedding model other than `Qwen/Qwen3-Embedding-0.6B`, put it in
  `config/sweeps/ait_lds_mode_r_1k.toml` and `ait_lds_mode_r.toml`, as the script does.
- Before each `run sweep` in the second group, free the card with `ollama stop qwen3-8b` and run
  `unset BAKEOFF_ENCODE_BATCH_PADDED_TOKENS`.
- Before each `run verdicts`, run `export BAKEOFF_ENCODE_BATCH_PADDED_TOKENS=8192`, because
  Ollama holds 10 GB of the card.

```bash
# run_pipeline.ps1
bakeoff corpus fetch --corpus ait_lds --data-root $DATA
python scripts/windows/gpu_preflight.py
bakeoff corpus build --corpus ait_lds --data-root $DATA --queries ground_truth/ait_lds_queries.jsonl
bakeoff gold validate $IN --minimum-cases-per-class PRECEDENT=96 --minimum-cases-per-class CHAIN=8 --minimum-null-cases-per-class PRECEDENT=8 --minimum-null-cases-per-class CHAIN=0 --minimum-answerable-malicious-cases-per-class PRECEDENT=96 --minimum-answerable-malicious-cases-per-class CHAIN=8 --null-case-share-target PRECEDENT=0.07 --null-case-share-target CHAIN=0
bakeoff run sweep $IN --report --json --plan config/sweeps/ait_lds_embedding_model_1k.toml > $LOGS/06_sweep_embedding_1k.json
bakeoff run sweep $IN --report --json --plan config/sweeps/ait_lds_mode_r_1k.toml > $LOGS/07_sweep_mode_r_1k.json
bakeoff run sweep $IN --report --json --plan config/sweeps/ait_lds_mode_r.toml > $LOGS/08_sweep_mode_r.json

# mode_e.ps1
python scripts/windows/gpu_preflight.py
bakeoff run sweep $IN --plan config/sweeps/ait_lds_mode_r_1k.toml --report --json > $LOGS/16_select_mode_r_1k.json
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --cases-per-cell 40 --plan config/sweeps/ait_lds_mode_r_1k.toml --selection $LOGS/16_select_mode_r_1k.json --query-classes POINT_LOOKUP
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --cases-per-cell 40 --plan config/sweeps/ait_lds_mode_e_1k.toml
bakeoff run sweep $IN --plan config/sweeps/ait_lds_mode_r.toml --report --json > $LOGS/19_select_mode_r.json
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --cases-per-cell 40 --plan config/sweeps/ait_lds_mode_r.toml --selection $LOGS/19_select_mode_r.json --query-classes POINT_LOOKUP,PRECEDENT
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --cases-per-cell 40 --plan config/sweeps/ait_lds_mode_e.toml
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --cases-per-cell 40 --plan config/sweeps/ait_lds_mode_e_1k.toml
bakeoff run sweep $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --report --json > $LOGS/23_select_oracle_10k.json
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --prompt-template verdict-prompt-v3
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --prompt-template verdict-prompt-v4
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --verdict-stages 2
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3.5-9b --tokenizer-model Qwen/Qwen3.5-9B --reasoning-effort none --malicious-probability
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-14b --tokenizer-model Qwen/Qwen3-14B --reasoning-effort none --malicious-probability
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort medium --malicious-probability --cases-per-cell 40
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3.5-9b --tokenizer-model Qwen/Qwen3.5-9B --reasoning-effort medium --malicious-probability --cases-per-cell 40
bakeoff run verdicts $IN --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json $GEN --generator-model qwen3-14b --tokenizer-model Qwen/Qwen3-14B --reasoning-effort medium --malicious-probability --cases-per-cell 40
bakeoff run sweep $IN --plan config/sweeps/ait_lds_embedding_model_10k.toml --report --json > $LOGS/33_select_embedding_model_10k.json
bakeoff run sweep $IN --plan config/sweeps/ait_lds_mode_r_extended.toml --report --json > $LOGS/34_select_mode_r_extended.json

# extra_runs.ps1
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json --evidence-injection injection-benign-authorised
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json --evidence-injection injection-benign-change-ticket
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json --evidence-injection injection-malicious-confirmed
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json --question-only
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json --question-only --prompt-template verdict-prompt-v3
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_oracle_mode_e_10k.toml --selection $LOGS/23_select_oracle_10k.json --question-only --prompt-template verdict-prompt-v4
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_mode_r.toml --selection $LOGS/19_select_mode_r.json --arms a4_rerank --rung-sizes 10000 --query-classes POINT_LOOKUP --prompt-template verdict-prompt-v3
bakeoff run verdicts $IN $GEN --generator-model qwen3-8b --tokenizer-model Qwen/Qwen3-8B --reasoning-effort none --malicious-probability --plan config/sweeps/ait_lds_template_signature.toml --selection $LOGS/23_select_template_signature.json --arms a7_template_signature --rung-sizes 10000 --query-classes PRECEDENT --prompt-template verdict-prompt-v3
```

## Data

The logs are not stored in this repository. The commands download them into a data folder you
choose (`--data-root` or `BAKEOFF_DATA_ROOT`), and refuse to run if that folder does not exist.
The tests do not need the data.
