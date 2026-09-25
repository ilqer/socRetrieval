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
| `scripts/windows/` | The exact scripts used for the reported runs |
| `tests/` | Tests, which run on small built-in sample data |

`ARCHITECTURE.md` explains how the code is built and why, in more detail.

## Setup

You need an NVIDIA GPU with 16 GB of memory, Python 3.12, [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com) 0.12.11 or newer.

```bash
uv sync --all-groups --all-extras
uv run --no-sync python scripts/windows/gpu_preflight.py    # should print your GPU and "matmul ok True"
uv run --no-sync pytest                                      # all tests should pass
```

Always use `uv run --no-sync` after the first install. A plain `uv run` reinstalls without the GPU
packages and removes torch.

Set up the language models. The model files raise Ollama's context size; without them Ollama cuts
long prompts without telling you.

```bash
ollama pull qwen3:8b && ollama create qwen3-8b -f config/ollama/qwen3-8b-32k.Modelfile
ollama pull qwen3.5:9b && ollama create qwen3.5-9b -f config/ollama/qwen3.5-9b-32k.Modelfile
ollama pull qwen3:14b && ollama create qwen3-14b -f config/ollama/qwen3-14b-16k.Modelfile
```

## Running the study

The scripts in `scripts/windows/` run everything in order and write a log line per step. They
expect the data in `$HOME\bakeoff-data` and the Python environment in `$HOME\.venvs\socRetrieval`;
change the paths at the top of each script if yours differ.

1. `run_pipeline.ps1` downloads the AIT-LDS data set, cuts it into the three sizes, checks the test
   questions and runs every search method. About 3 hours.
2. `mode_e.ps1` gives each method's results to the language model for a verdict, runs the
   baselines, and tests different models and prompts on perfect evidence. About 14 hours; the
   longest parts are the search runs at the two larger sizes (about 3 hours) and the last, wider
   search sweep (5 to 6 hours). Restart from a step with `-StartAt <step number>`.
3. `extra_runs.ps1` runs the extra checks below on the language model. About 35 minutes.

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
| `bakeoff corpus fetch` / `corpus build` | Download the data, cut it into the three sizes |
| `bakeoff gold validate` | Check the test questions and their answers |
| `bakeoff run sweep` | Run the search methods and score them |
| `bakeoff run verdicts` | Give the found lines to the language model for a verdict |
| `bakeoff run controls` | Run the classical detector and the Suricata baseline |
| `bakeoff report tables` / `report verdicts` / `report verdict-steps` / `report injection` | Turn runs into the tables in `results/` |

Add `--help` to any command to see its options. The scripts show the exact options used.

Every run is saved in `<data folder>/runs/run-<time>/`. A run that stops halfway can continue with
`--resume-from <the run's .progress.jsonl file>`.

## Data

The logs are not stored in this repository. The commands download them into a data folder you
choose (`--data-root` or `BAKEOFF_DATA_ROOT`), and refuse to run if that folder does not exist.
The tests do not need the data.
