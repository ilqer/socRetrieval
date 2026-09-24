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

## Data

Corpora are **not** stored in this repository and are not downloaded by the test suite. The whole
suite runs against the small committed fixtures in `tests/fixtures/`, with no corpus present.
`bakeoff corpus fetch` refuses to run without an explicit data root that already exists, supplied
by `--data-root` or `BAKEOFF_DATA_ROOT`.
