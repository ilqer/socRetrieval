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

## Data

Corpora are **not** stored in this repository and are not downloaded by the test suite. The whole
suite runs against the small committed fixtures in `tests/fixtures/`, with no corpus present.
`bakeoff corpus fetch` refuses to run without an explicit data root that already exists, supplied
by `--data-root` or `BAKEOFF_DATA_ROOT`.
