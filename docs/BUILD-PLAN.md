# Build plan

Ordered phases. Each one ends at a gate that can be checked by running a command. A phase is not
done because the code exists; it is done because the gate passes.

Read `ARCHITECTURE.md` first. It is the contract; this file is the sequence.

Two machines: a macOS laptop for writing code and running the fixture suite, and a Windows box with
an RTX 5070 Ti (via WSL2) that holds every corpus and runs every real measurement. **No corpus is
ever downloaded to the laptop.** Everything below is designed so that is not a hardship.

---

## Phase 0 — Skeleton

Nothing measures anything yet. This phase exists so that every later phase is cheap.

1. `uv init`, Python 3.12 pinned, `uv.lock` committed.
2. The four packages from `ARCHITECTURE.md` section 3, each with an `__init__.py` and nothing else.
3. `config/protocol.toml` — every frozen protocol constant, each with its provenance comment. This
   is the single machine-readable copy; nothing else declares a protocol number.
4. `config/corpora.toml` — the corpus manifest: name, version, record id, url, sha256, licence, size.
5. `domain/errors.py` — the exception hierarchy.
6. `application/ports.py` — the eleven Protocols from section 6.1, with no implementations.
7. `application/arm_registry.py` — empty registry plus the decorator that populates it.
8. `entrypoints/compose.py` and `entrypoints/cli.py` — a CLI that can print the resolved
   configuration and its hash, and do nothing else.
9. Tooling: `ruff`, `mypy --strict`, `import-linter` with the layers and domain-purity contracts,
   pre-commit, and a CI workflow running all of it plus `pytest`.
10. `tests/fixtures/` — the tiny hand-built corpus: a few hundred lines across two source formats,
    one labelled attack run with distinct steps, benign sessions, and a gold set worked out by hand
    and written down as the expected values.

**Gate.** `ruff check`, `mypy --strict`, `lint-imports` and `pytest` all pass on an empty-but-wired
repo, and `bakeoff config show` prints a stable config hash twice in a row. Prove the Open/Closed
gate now, on a scratch branch: add a trivial passthrough arm and confirm it took one new file and
one registry line. Throw the branch away.

---

## Phase 1 — Events on disk

Turn raw corpus files into one immutable, queryable event store per corpus and rung.

1. `RawLogRecord` -> `NormalizedEvent` mapping, with the frozen field tuple and the edge mapper.
   Test-first: the normalizer is pure.
2. `CorpusLoader` implementations, starting with the primary corpus. Fixture loader first, so the
   test suite has something to load before any real data exists.
3. `TemplateMiner`: Drain3 with a mask-first configuration, and `NoOpTemplateMiner`. Templates are
   added as a field and never replace raw text. Both implementations exist from day one because
   the with/without ablation is the point.
4. The subsampler. Test-first, because three rules must hold simultaneously and each is easy to
   break silently: whole units only (never random lines), constant native anomaly ratio, and strict
   nesting so the small rung is a subset of the large one.
5. `EventStore` over Parquet + DuckDB, plus the in-memory implementation used by tests.
6. `bakeoff corpus fetch` and `bakeoff corpus build`, both refusing to run without an explicit
   existing data root.

**Gate.** On the Windows box: one corpus fetched, checksums verified, three nested rungs built,
and `bakeoff corpus verify` confirming nesting, anomaly ratio, and whole-session integrity. On the
laptop: the identical pipeline runs end to end on fixtures in under a second.

---

## Phase 2 — Ground truth

The part that decides whether any later number means anything.

1. The `QueryRecord` wire schema and its mapping to `EvaluationQuery`.
2. The predicate evaluator, test-first. It is shared by point-lookup gold, one of the shortcut
   baselines, and the text-to-query arm's validation, so it gets one implementation.
3. The three gold functions, test-first, each with the hand-computed fixture expectations from
   phase 0. Gold is computed per rung, never stored.
4. Null queries: an empty gold set makes the query a null query, and the target share per class is
   a protocol constant.
5. Hard negatives: per query, benign events sharing the anchor's entity but not the answer, pinned
   into the smallest rung the query is used at.
6. `bakeoff gold validate` — every query's bedrock present at its minimum rung, every class meeting
   its count and null-share target, no query whose gold is empty by accident rather than by design.
7. Authoring: queries are written by hand into JSONL, validated by the command above. Budget real
   time for this; it is the longest human task in the project and it cannot be generated.
8. **Draw the tuning and reporting split**, once per class and corpus, with the fixed seed, split by
   seed cluster so paraphrases never straddle it. Write it down as part of the ground truth. Every
   later phase selects configurations on the tuning split and reports on the other, and the split is
   never redrawn.

**Gate.** `bakeoff gold validate` passes on the fixture corpus with a deliberately broken query
rejected for each rule. The counts per class meet the protocol targets on the real corpus, and the
split is reproducible from the seed.

---

## Phase 3 — Tier 1 arms, retrieval only

No generator, no cost, no tokens. Most of the configuration space dies here.

**Each arm decides its own sweep extent in its own phase**, once its costs are measured rather than
estimated, and records what it tried in the run manifest. The selection rules are not the arm's to
choose: tune on the tuning split, report one configuration per class and rung, never select on the
reporting split.

Order is cheapest first, and each arm is a new file plus a registry line:

1. **A1 BM25** — `bm25s` over the rendered event. The renderer is shared with every other arm that
   needs event text, so it is written once with a named render profile.
2. **C3 shortcut baselines** — time proximity, same entity, single-field classifier, attack-only
   tokens. Built early on purpose: if a query class is solvable by time alone, that is a fact about
   the ground truth and it is cheaper to learn now than after six arms exist.
3. **A2 dense** — embeddings plus exact search over a numpy memmap.
4. **A3 hybrid** — the full fusion grid, not one configuration: method crossed with the RRF
   constant and the convex weight, including both pure endpoints. It costs nothing to sweep, and
   crossing it with the three chunk-unit variants is still free.
5. **C0 oracle** — gold evidence handed straight through. It is a `Retriever`, which is why it fits
   the same port.
6. **A0 long context at the smallest rung** — the whole corpus as evidence.

**Gate.** The full tier-1 sweep runs end to end in seconds per configuration and costs nothing. The
retrieval scorer produces every mode-R metric per arm x rung x class, and the results table is
written atomically with a manifest.

---

## Phase 4 — The harness and the scorer

Test-first throughout; this is the research result expressed as code.

1. `RetrievalScorer` — every mode-R metric, computed from the top-100 list.
2. Significance: paired comparisons within a single cell, exact McNemar for binary outcomes, paired
   bootstrap for continuous ones resampled by seed cluster, Holm-Bonferroni within the cell.
3. The decision rule for a cell: an arm wins only if its confidence interval against every other arm
   excludes zero; otherwise the cell reports the tied set with its tie-break reason.
4. `ResultSink` to Parquet, one table per corpus x class x rung, never pooled.
5. `bakeoff run sweep` driving arm x rung x class from a run config file, with the staged caches
   from `ARCHITECTURE.md` section 16 — normalise, template-mine, render, tokenise, score, embed,
   fuse, cut — each keyed by the hash of the stages below it. Written without them, a sweep repeats
   work that four orders of magnitude more compute would produce identically.
6. Split enforcement: the runner refuses to score a configuration on the reporting split until that
   arm's selection is closed, and records the sweep extent in the manifest either way.

**Gate.** Metric implementations match hand-computed fixture values exactly. A synthetic pair of
arms with a known difference is correctly called significant, and a synthetic tie is correctly
called a tie.

---

## Phase 5 — Tier 2

1. **A4 hybrid + cross-encoder rerank** — retrieve wide, rerank narrow. The `Reranker` port is
   created here, not earlier, because this is where the second implementation becomes real.
2. **C2 rules floor** — the IDS alerts shipped with the corpus, mapped to cases and scored as
   verdicts. No retrieval metrics; it is a precision floor.
3. **C1 supervised classical detector** — a random forest on message-count vectors over session
   windows with a chronological split. Scored on verdict false negatives and false positives only.
   Its features must pass the shortcut check from phase 2, or the control is measuring contamination.

**Gate.** All three produce verdict-column results. C1's shortcut check is run and reported rather
than assumed to pass.

---

## Phase 6 — Tier 3 and the generators

1. **`Generator` implementations.** `FakeGenerator` first so the end-to-end path is testable with
   no model at all. Then the local server on the GPU box. Then the manual transcript path with its
   prompt writer, batcher, and strict response ingester.
2. The prompt template, with its verdict schema block generated from the `Verdict` dataclass.
3. **A5 agentic text-to-query** — natural language to SQL against DuckDB, executed, results as
   evidence. The only arm that can do exact filters and aggregation.
4. **A6 agent + BM25** — the loop over the lexical index.
5. `VerdictScorer` — all mode-E metrics, deterministic, no model judging another model.

**Gate.** The full end-to-end path runs with `FakeGenerator` in the test suite. On the GPU box, one
real case produces a schema-valid verdict with valid citations, with token counts and latency
recorded.

---

## After the build

Mode E on the surviving arms, the oracle gap per arm and class, the adversarial pass, then the
decision table. That work is analysis, not construction, and is planned separately.

---

## Two standing risks

**Manual generation is the bottleneck, not the budget.** With no API key, every mode-E case is
either a local model call or a paste. Design for it: mode E runs on the stratified subset only,
cases are batched per prompt, and the local generator is the primary path precisely because it is
the one that scales without your attention. Do not let the absence of an API key quietly shrink the
matrix; let it shrink the *number of end-to-end cases*, which the protocol already anticipates,
while every mode-R sweep stays complete.

**Ground truth is where the schedule slips.** Phases 0, 1 and 3 are mechanical and fast. Phase 2 is
hand authoring plus judgement, and it gates everything downstream. Start writing queries during
phase 1 rather than waiting for phase 2 to formally begin.
