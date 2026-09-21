# Architecture

The contract every part of this repo is built against. It changes only by editing this file first.

---

## 1. What this measures

The pipeline is fixed: `EDR/NDR/SIEM -> SOAR -> [retrieval layer] -> LLM -> structured verdict`.
Only the bracketed box varies. The deliverable is a decision table: which retrieval architecture
wins, at which corpus scale (1k / 10k / 100k), for which query class
(`POINT_LOOKUP` / `PRECEDENT` / `CHAIN`), at what latency and token cost.

Eleven implementations sit behind one interface: seven retrieval arms (A0 long-context, A1 BM25,
A2 dense, A3 hybrid, A4 hybrid + rerank, A5 agentic text-to-query, A6 agent + BM25) and four
controls (C0 oracle evidence, C1 supervised classical detector, C2 rules floor, C3 shortcut
baselines). That number is the reason this repo is structured rather than scripted: a benchmark
whose arms are not mechanically comparable measures nothing.

Three run modes: **R** (retrieval only, no generator, most of the config space dies here for free),
**E** (end to end, generator produces a verdict), **O** (oracle evidence to the generator, upper
bound for retrieval-failure attribution).

---

## 2. Decisions

| Decision | Choice | Why | What it costs |
|---|---|---|---|
| Language | Python 3.12 | Every arm's library is Python only: `bm25s`, `drain3`, `sentence-transformers`, cross-encoders, `scikit-learn`, `scipy` | No compiler-enforced layering, so it is installed by tooling instead (section 14) |
| Naming | PEP 8 `snake_case` | Each language keeps its own conventions; a `PascalCase` Python function is a smell, not consistency | Reads differently from C#/Java habits |
| Toolchain | `uv` | One tool for interpreter, venv, resolution and lock; `uv.lock` pins the environment, which the protocol requires as part of every run's config hash | A tool to install on both machines |
| Event store | Parquet + DuckDB | Zero ops, one immutable file per corpus x rung, and real SQL for the A5 text-to-query arm | Single process, no concurrent writers |
| Lexical index | `bm25s` | Genuine BM25; a database's `ts_rank` is not BM25 and would silently confound the A1/A2/A3 comparison | Separate index artifact from the event store |
| Vector search | Exact, numpy memmap | At <=100k rows exact search is cheap everywhere; approximate search introduces a recall confound that has nothing to do with the arm | No ANN experience gained, deliberately |
| Vector engine comparison | Out of scope | Config choices inside an engine move results more than engine choice does | Cannot answer "which vector DB" if asked; answer is that the question is the wrong axis |
| Wiring | Composition root + registry, no framework | DIP without runtime magic; the type checker sees the whole graph | Wiring is written by hand, once |
| Generator | Port with three implementations | No API key exists; see section 6.2 | Mode E is manual or local, not automated hosted |
| Datasets | Windows box only | Stated constraint; the Mac never holds a corpus | Every adapter must be testable against committed fixtures |

---

## 3. Layers and the dependency rule

```
bakeoff/
  domain/          pure: events, queries, gold functions, metric maths, rules
  application/     use cases + ports (every abstraction in the repo lives here)
  adapters/        DuckDB, bm25s, embeddings, Drain3, corpus loaders, generators
  entrypoints/     CLI and the composition root
```

Imports point inward and never outward:

```
domain        -> stdlib, numpy, scipy only
application   -> domain
adapters      -> application, domain
entrypoints   -> everything;  nothing imports entrypoints
```

`domain` may not import `duckdb`, `requests`, `httpx`, `subprocess`, `argparse`, `torch`,
`sentence_transformers`, or anything else that performs I/O. This is checked by `import-linter` in
CI, not by discipline. Layering that is not machine checked decays within weeks.

Ports are `typing.Protocol`, so an adapter implements one without importing it and the dependency
arrow stays pointed inward.

**One known location.** Every abstraction lives in `application/ports.py` and nothing else defines
one. "Is this an interface?" becomes "is it in `ports.py`?", answerable by import path rather than
by remembering a convention. Python `Protocol`s take no `I` prefix; they are named for the role
they fill (`EventStore`, `Retriever`, `TemplateMiner`).

---

## 4. One definition of every shared constant

The highest-value rule in this repo. A constant that two components must agree on, declared twice
and policed by a comment, is a silent-corruption bug waiting to fire. A comment is not a constraint.

**`config/protocol.toml` is the single machine-readable copy of the frozen protocol.** It holds the
rung sizes and their nesting rule, the anomaly ratio policy, the top-k set, the fusion grid
(method x RRF k x convex alpha), the chunk-unit variants, the shortcut-check thresholds, the null
query target, the significance parameters, and the field list. Each value carries its provenance as
a TOML comment naming the evidence-report section or paper ID it came from.

It is loaded once at the composition root into a frozen `ProtocolConstants` object and handed down.
Nothing anywhere else redeclares a protocol number. A literal `0.9`, `60`, or `100_000` appearing in
`domain/` or `adapters/` is a defect, not a style issue.

Four invariants deserve naming because each has two natural homes and will drift if allowed:

1. **The verdict schema.** The prompt tells the model what JSON to emit; the parser decides what is
   valid. Declared by hand in both places, the producer renames a key, the consumer still imports
   cleanly, and it fails at runtime as a missing field. The prompt's schema block is **generated
   from the `Verdict` dataclass**. There is one definition.
2. **The normalized field list.** Used by the normalizer, the predicate evaluator, the BM25 text
   renderer, the DuckDB table schema, and the C3/S3 single-field classifier. One frozen tuple,
   imported by all five.
3. **The config-hash input set.** Every element the protocol holds constant across arms feeds the
   hash. If the hash is computed from a hand-written list that someone forgets to extend, runs with
   materially different settings pool together and the results are wrong without ever looking wrong.
   Derived from the frozen run-configuration object, not from a list.
4. **Rung membership.** Gold is a function `gold(query, rung)`, never a stored list, because
   subsampling changes which events exist. Any stored gold set is a bug.

---

## 5. Data contracts

A DTO carries data across a boundary. It is not a domain object and not a configuration object.
Frozen, no behaviour beyond serialization, and named for the boundary and direction.

**Never let a domain object cross the wire, and never let a wire DTO into the domain.** Mapping
happens at the edge, once. Skipping this is how a corpus's field rename becomes a domain change.

### 5.1 Wire DTOs (edge only, `adapters/`)

| DTO | Boundary | Shape |
|---|---|---|
| `RawLogRecord` | corpus file -> loader | source path, line number, raw text, source system |
| `EventRow` | domain <-> Parquet/DuckDB | the flat columnar row; column names are the storage contract |
| `QueryRecord` | ground-truth JSONL -> domain | the authored query schema, abbreviated keys as written on disk |
| `VerdictResponse` | generator output -> domain | the raw JSON the model emitted, before validation |
| `CorpusManifestEntry` | `corpora.toml` -> domain | name, version, record id, url, sha256, licence, bytes |

### 5.2 Domain types (`domain/`)

Frozen dataclasses, `slots=True`, validated at construction so illegal states are unconstructable
rather than merely undocumented.

```
NormalizedEvent      event_id, timestamp_utc, source_system, entities, template_id,
                     severity, message, raw_line, labels
EventEntities        host, user, process, source_ip, destination_ip, file_hash
EventLabels          is_attack, run_id, step_label            # absent on benign events
CorpusSlice          corpus_id, rung_size, subsample_seed, manifest_hash, event_count
EvaluationQuery      query_id, query_class, corpus_id, minimum_rung, text, anchor,
                     predicate, seed, expected, hard_negative_ids, provenance
QueryAnchor          event_id, timestamp_utc
FieldPredicate       combinator, conditions                   # POINT_LOOKUP only
SeedIncident         event_ids, step_labels, run_id           # PRECEDENT and CHAIN only
ExpectedOutcome      classification, answer_set, should_abstain
RetrievedEvidence    event_id, rendered_text, score, rank
RetrievalResult      query_id, arm_id, evidence, retrieval_latency_ms, config_hash
Verdict              classification, confidence, cited_event_ids, answer_set,
                     rationale, has_abstained
GenerationResult     verdict, input_token_count, output_token_count,
                     generation_latency_ms, provider, model_version
RetrievalMetrics     recall_at_k, hit_at_k, mrr, ndcg_at_10, incident_recall_at_10,
                     step_recall_at_k, all_steps_found_at_k, null_score_margin,
                     p50_latency_ms, p95_latency_ms, index_build_seconds, index_size_bytes
VerdictMetrics       false_negative_rate, false_positive_rate, correct_abstention_rate,
                     wrongful_abstention_rate, answer_set_f1, citation_validity,
                     citation_precision, citation_recall, order_agreement_tau,
                     gated_correctness, input_tokens_per_case, cost_per_case
RunManifest          run_id, config_hash, protocol_version, corpus_manifest_hash,
                     code_revision, lockfile_hash, hardware_profile, started_at_utc
```

`RetrievalMetrics` and `VerdictMetrics` are separate types because modes R and E produce disjoint
measurements. A single `Metrics` blob with half its fields null at any given moment is a stringly
typed record wearing a dataclass.

**No `dict[str, Any]` crosses a module boundary.** An untyped map crossing a boundary is an
undocumented DTO; it gets a type. This is enforced by `mypy --strict` plus a ruff ban on bare
`-> dict` returns in `application/` and `domain/`.

---

## 6. Ports, and the substitution axis each one earns

An abstraction is justified by a named axis, not by taste: *what gets swapped, and what breaks today
if you swap it?* A hypothetical answer means the abstraction is not built yet.

### 6.1 Built from the start

| Port | Axis | Real implementations |
|---|---|---|
| `Retriever` | the benchmark itself | A0-A6 plus C0 and C3, eleven total |
| `CorpusLoader` | corpus format | AIT-LDS, CAM-LDS, LANL, LogHub, fixture |
| `TemplateMiner` | the Drain3 ablation is the axis | Drain3, `NoOpTemplateMiner` |
| `EventStore` | production vs test | DuckDB/Parquet, in-memory |
| `LexicalIndex` | composed by A1, A3, A4, A6 | `bm25s`, in-memory fake |
| `VectorIndex` | composed by A2, A3, A4 | exact numpy, in-memory fake |
| `EmbeddingModel` | device and test substitution | CUDA, CPU, deterministic fake |
| `Generator` | see 6.2 | local server, manual transcript, fake |
| `Scorer` | mode R vs mode E | `RetrievalScorer`, `VerdictScorer` |
| `ResultSink` | durability vs test | Parquet writer, in-memory |
| `Clock` | determinism in tests | system, frozen |

### 6.2 The generator, given no API key

Three implementations, all behind one port:

- **`LocalServerGenerator`** — a quantised instruct model served locally on the GPU box. The only
  path that is fully automated, temperature 0, reproducible, and free. This is the primary Mode E
  generator. Note that the security-tuned 8B model named in the earlier plan was demoted on measured
  evidence (71% vs 94% recall); pick a strong general instruct model instead and record the choice.
- **`ManualTranscriptGenerator`** — writes `runs/<run_id>/prompts/<batch>.md`, waits, and ingests
  `runs/<run_id>/responses/<batch>.json` that you paste back from a hosted chat subscription. Cases
  are batched per prompt to keep the manual effort bounded, and Mode E only ever runs on the
  stratified subset the protocol requires, not the full matrix. Ingestion validates against the
  generated verdict schema and fails loudly on malformed JSON rather than silently dropping a case.
- **`FakeGenerator`** — deterministic, used by every test so the harness is complete end to end
  before a single real token is generated.

**Recorded limitation.** A hosted chat UI is not an API call at temperature 0: the sampling
parameters and any provider-side system prompt are outside your control, so the protocol's
"hold the generator constant" condition holds only partially for that implementation. Provider,
model version string and date go into the run manifest, the repeat-variance check runs on a subset,
and the constraint is reported in the results rather than hidden. The local generator does not have
this problem, which is why it is primary.

### 6.3 Deferred until a second implementation exists

`Reranker` (one implementation until A4 is built), agent tool interfaces (until A5 and A6),
and anything resembling `RetrieverFactory`, `ScorerProvider`, or `MetricsService`. The rule of three
applies: an interface with one implementation and no test needing a second is deleted on sight.

### 6.4 The Open/Closed gate

Adding an arm touches **exactly one new file plus one registry line**. Arms register by key into
`application/arm_registry.py`; the run config's `arm_id` is validated against what is actually
registered, never against a hardcoded tuple. If a new arm ever requires editing an `if arm_id ==`
chain in several files, that chain is the defect.

---

## 7. Wiring, options, and configuration

**Options objects.** Anything taking more than three related parameters gets one frozen, validated
options object: `BM25Options`, `DenseOptions`, `HybridFusionOptions`, `SubsampleOptions`,
`GeneratorOptions`. They carry configuration and no behaviour; a method with logic on an options
class belongs to the component being configured. Shared settings live on a base
(`RetrieverOptions`) and arm specifics subclass it.

**One resolution order, stated once:** defaults -> `config/protocol.toml` -> run config file ->
environment -> CLI flags. Resolution happens only at the composition root, which hands every
component a finished, frozen object. No component reads the environment or the filesystem to
discover its own configuration.

**Composition root.** `entrypoints/compose.py` is the one place that knows which concrete class
implements which port. It reads the resolved configuration, builds the adapters, wraps them in the
behaviours below, and returns a ready use case. Everything else receives its collaborators.

---

## 8. Cross-cutting concerns are behaviours

Timing, token accounting, caching and structured logging are not parameters on `retrieve()`.
A signature like `retrieve(query, k, *, time_it=True, log=True, cache=False)` is three concerns
braided into the one thing the method is for. Each becomes a decorator composed at the wiring point,
independently testable, and the arm implementations drop to the actual retrieval.

**Granularity rule.** Wrap at the **per-query** boundary — hundreds of calls per run, so the
indirection is free and the measurement is exactly what the protocol asks for. Never wrap at the
per-event boundary; a corpus is 100k events and a decorator there is measurable overhead inside the
latency number you are trying to report.

**Logging.** One structured event stream carrying fields, not interpolated strings. `print` is
banned outside the console adapter and the ban is a lint rule. Two hand-maintained output paths
always diverge.

---

## 9. Errors and named rules

One root exception, `BakeoffError`, with typed descendants: `CorpusNotAvailable`,
`ChecksumMismatch`, `IndexBuildFailed`, `EmptyGoldSet`, `VerdictSchemaViolation`,
`ConfigHashMismatch`, `RungNestingViolation`, `BedrockMissingAtMinimumRung`.

Every `except` either handles a named type or re-raises. `except Exception: pass` in a data path is
how a week of runs is lost without anyone finding out why.

**Domain rules are named objects, not inline conditionals.** A rule is a predicate plus a message,
testable alone and greppable in logs. The rules worth naming here:

- `NullQueryRequiresAbstention` — an empty gold set makes the query a null query
- `PrecedentExcludesSeedRun` — same-run near-duplicates are not precedent
- `BedrockPresentAtMinimumRung` — a query's seed events and hard negatives must exist at the
  smallest rung it is used at, or the query is invalid there
- `RungsAreNested` — 1k is a subset of 10k is a subset of 100k
- `SubsampleDrawsWholeUnits` — whole sessions and whole labelled steps, never random lines
- `CitationsMustExistInEvidence` — a cited event id absent from what the model was given is a
  hallucinated citation and is counted as such

The worst form of a rule is one enforced by a silent `continue`: that is invisible data loss. Every
violation is named, counted, and surfaced in the run manifest.

---

## 10. Determinism and run identity

- Every run writes `runs/<run_id>/manifest.json` before it writes anything else.
- The config hash covers the generator and its version, the prompt template, the evidence block
  format, the corpus version and manifest hash, the subsample seed, the normalization code
  revision, the template-miner configuration including its mask regex set, the evidence ordering
  rule, the hardware profile, and the arm's own options. **Runs with different hashes are never
  pooled.**
- **Multi-step writes are transactional.** A run producing an events file, an index and a results
  table must not leave a state a later read would happily load. Write to a temporary directory,
  fsync, then rename atomically. All of it commits or none of it does.
- Seeds are explicit and recorded. Nothing calls an unseeded random source.

---

## 11. Naming

PEP 8 casing (`snake_case` functions and variables, `PascalCase` classes, `SCREAMING_SNAKE_CASE`
module constants, `_leading_underscore` for private), plus these quality rules, which are what
actually make it read like English:

1. **Units and frame of reference are part of the name.** `retrieval_latency_ms`,
   `index_build_seconds`, `corpus_size_events`, `evidence_token_budget`, `timestamp_utc`.
   Never `t`, `n`, `size`, `delay`.
2. **Booleans read as assertions.** `has_gold_events`, `should_abstain`, `is_attack_labelled`,
   `can_answer_from_rung`.
3. **Functions are verb phrases.** `compute_step_recall`, `render_event_for_index`,
   `subsample_preserving_anomaly_ratio`. A function named with a bare noun is a property or is
   badly named.
4. **Predicates are questions returning bool:** `is_`, `has_`, `should_`, `can_`.
5. **Symmetry.** `load`/`save`, `build`/`drop`, `open`/`close`. Never `load`/`write`.
6. **No type in the name.** Not `events_list`, `query_dict`, `score_float`.
7. **No `Manager`, `Helper`, `Util`, `Handler`, `Processor`, `Data`, `Info`** in a class or folder
   name. They mean "miscellaneous". Name the actual job.

8. **Plain words over clever ones.** Prefer the word a colleague would say out loud. A past
   participle standing in for a noun (`templated`, `materialised`, `realised`, `planned`) names a
   state, not a thing, and the reader has to reconstruct what thing is in that state: say
   `events_with_templates`, `all_events`, `actual_attack_events`, `rungs_to_write`. This rule is
   about vocabulary, not length; `event_ids_by_document` beats `mapping`.
9. **A word this project has already claimed means only that.** `run` is an attack run, `generator`
   is the LLM port, `slice` is a stored rung. Reusing one for a local variable that means something
   else (a session run, a shuffler) reads as the domain term and is worse than a long name.

**Abbreviation allow-list.** Only these appear abbreviated; everything else is spelled out. Without
a written list, abbreviations expand into something wrong.

```
id  ip  url  utc  json  csv  toml  sql  api  cli  ci  http
llm  rag  bm25  rrf  ndcg  mrr  fn  fp  tp  tn  k
soc  edr  ndr  siem  soar  ids  ocsf  ttp  cve  ioc
```

Note `ts` is **not** on the list: the ground-truth JSONL uses `ts` as a wire key, and the domain
type spells it `timestamp_utc`. That difference is exactly what the edge mapper in section 5 is for.

---

## 12. Comments

Delete comments that restate the code; keep comments that carry knowledge no identifier can hold.

```python
# DELETE - the rename made it redundant
# number of retrieved documents
k = 10                          ->   retrieved_evidence_count = 10

# KEEP - irreplaceable, no name can encode this
# Excludes the seed run so same-run near-duplicates cannot count as precedent:
# without it a retriever scores by recency and looks like it found a precedent.
candidate_events = [e for e in rung if e.labels.run_id != seed.run_id]
```

Keep: the reason a threshold has the value it has, with the evidence-report section or paper ID it
came from; why the obvious approach was not taken; corpus quirks and workarounds. Every protocol
threshold in code carries its provenance, because the number is defensible only with its source.

Docstrings are for public functions in `domain/` and `application/` and state the contract, not the
implementation.

---

## 13. Testing

**Test-first on pure logic. Tests after on adapters.**

Test-first, one failing test at a time, for everything whose correctness *is* the research result:
the gold functions for all three query classes, the predicate evaluator, the metric computations,
the significance tests, the subsampler's anomaly-ratio and whole-unit guarantees, the rung nesting
check, the normalizer, the C3 shortcut baselines, and the citation validator. These are pure, fast,
and a silent bug in any of them invalidates every table in the final report.

Tests after, against committed fixtures, for the adapters: corpus loaders, DuckDB store, `bm25s`
index, embedding model, generators.

**Fixtures are committed and tiny.** A few hundred hand-built lines per source format, with a known
attack run, known sessions, and a known gold set computed by hand. The whole suite runs on the Mac
in seconds with no corpus present. This is not a convenience; it is what makes the repo clone and
run anywhere, and it is the only way to develop when the data lives on another machine.

A green, fast suite is the single asset that makes restructuring survivable. `pytest --durations=10`
stays in CI so it does not quietly stop being fast.

---

## 14. Enforcement

Every rule above is machine checked, in both pre-commit and CI. Pre-commit alone is bypassable;
CI alone means failures are discovered late.

| Rule | Tool |
|---|---|
| Style, imports, bugbear, simplify, unused args, pathlib | `ruff` (`E,F,W,I,UP,B,SIM,RET,ARG,PTH,TID252`) |
| Naming | `ruff` `N`, including `N999` for module names |
| No bare `except Exception` | `ruff` `BLE` |
| No stray `print` | `ruff` `T20` |
| Types, no untyped boundaries | `mypy --strict` |
| The dependency rule | `import-linter`, layers contract plus a domain-is-pure forbidden contract |
| Lockfile integrity | `uv lock --check` |
| Suite speed | `pytest --durations=10` |

---

## 15. Data on disk

**Corpora exist only on the Windows/WSL2 box. Nothing downloads to the development Mac.**

- `config/corpora.toml` is versioned and holds, per corpus: name, version, record id, url, sha256,
  licence, and compressed size. It is a manifest, not data.
- `bakeoff corpus fetch` refuses to run without an explicit data root that already exists, supplied
  by `--data-root` or `BAKEOFF_DATA_ROOT`. There is no default path, so it cannot quietly write to
  whatever machine it happens to be on.
- Checksums are verified on arrival and the manifest hash enters the run config hash.
- One corpus requires a registration email stating intended use. The fetcher never attempts it; it
  prints what is needed and expects the files to be placed by hand.
- Corpora, indexes, model weights and run outputs are gitignored. Ground truth, manifests, configs
  and results tables are small, are the research record, and are versioned.

**Paths.** `pathlib` only, no string concatenation, no platform branches in domain or application
code. Nothing in this repo refers to a path outside it: it must clone and run on a bare machine.

---

## 16. Sweep execution and where the cost actually is

Mode R is free **per query**. It is not free **per configuration**, because a configuration can
force the corpus to be re-tokenised or re-embedded. Reading "mode R costs nothing" as "sweep the
full cross product" does not survive contact with the parameter table: the frozen sweep sets
multiply out to 589,824 configurations, which across nine class x rung cells is 5.3 million runs.

The axes are not equal, and the harness is structured around the difference:

| Stage | Axes | Cost | Reuse |
|---|---|---|---|
| Normalise | corpus, rung | once per corpus x rung | everything downstream |
| Template mine | Drain3 threshold, depth, ladder position | minutes, CPU | tokenisation and embedding |
| Render | chunk unit, session split, event rendering | seconds | tokenisation and embedding |
| Tokenise | sub-token emission | seconds, CPU | every BM25 scoring matrix |
| Score lexically | BM25 k1, b | seconds, CPU | cached ranked lists |
| Embed | embedding model | **minutes on the GPU, per pass** | cached ranked lists |
| Fuse | fusion method, RRF constant, convex weight | milliseconds | — |
| Cut to k | top-k per class | free | — |

Two consequences that the harness must implement rather than hope for:

1. **Build once, score many.** Every stage above is a cache keyed by the hash of the stages it
   depends on. A sweep over BM25 `k1` and `b` re-uses one tokenisation; a sweep over the fusion
   grid re-uses one pair of ranked lists and touches no index at all. Written naively — rebuild the
   whole pipeline per configuration — the same sweep costs four orders of magnitude more for
   identical results.
2. **Corpus embedding passes are the budget.** Lexical axes are CPU-seconds and effectively free.
   The dense axes force a full corpus embedding pass each: 640 passes per rung under the frozen
   sweep sets, which is 64 to 160 GPU-hours on the stated hardware. Choosing the embedding model
   at the smallest rung and then holding it fixed is the obvious way for that arm's phase to spend
   the budget.

The fusion grid is the one place where "nearly free" is exactly right: it operates on cached
ranked lists, so all eight configurations cross every chunk-unit variant at no additional cost.


### 16.1 Sweep extent is per arm; the selection rules are not

Each arm's phase decides its own sweep when that arm's real costs are measured rather than
estimated. A lexical sweep of several thousand configurations and a dense sweep of a dozen are both
legitimate, and they are not required to match.

What is frozen is how a configuration is *chosen*, because that is what keeps two arms with very
different sweep extents comparable:

- **Queries are split once** into a tuning split and a reporting split, 30/70, drawn per class and
  corpus with a fixed seed, split by seed cluster so paraphrases of one seed never straddle it.
- **Configuration selection happens on the tuning split only**, by the class's primary mode-R
  metric. The reporting split is touched once, by the winner, after selection is closed.
- **One configuration per arm per class x rung reaches the results table.** This is what keeps the
  Holm-Bonferroni correction correct: it corrects across arms within a cell, not across the
  configurations an arm tried internally. Without it, an arm that swept 5,120 configurations has
  thousands more chances to look good than one that swept twelve, and the correction never sees it.
- **Every run manifest records the arm's full sweep extent** and the configurations evaluated. An
  asymmetry between arms is legitimate, but it has to be visible in the results rather than buried
  in a build phase.

The tuning split is drawn once and never redrawn. Redrawing it after seeing results is selection on
the reporting split by another route.


## 17. Corpus build, as implemented in phase 1

Decisions taken while building the event store. Each changes a hash or a guarantee if reversed.

- **Units, not lines.** A rung is drawn from `SamplingUnit`s: one labelled attack step
  (`run_id/step_label`) or one benign session, keyed on `chunking.session_window_key` and split
  after `chunking.session_inactivity_split_minutes` of silence. An attack event never joins a
  benign session, or drawing that session would leak a label.
- **Nesting by construction.** Every rung takes a strict prefix of one seeded permutation of the
  units, after the pinned bedrock. A fill that skipped an oversized unit and carried on would break
  nesting for some draws, so a fill stops at the first unit that does not fit and the anomaly ratio
  lands within one unit of its target, never above it. `check_rungs_are_nested` runs on every build.
- **Templates are mined over the whole corpus before it is cut**, in two passes, because Drain3
  generalises a template as similar lines arrive. A template identifier is a hash of the template
  text, not Drain's arrival-ordered cluster number, so it is stable across rungs and stream order.
  Drain3's numeric-token heuristic is switched off: masks run first, so nothing needs guessing.
- **A slice's identity is corpus, rung, seed and a hash of the corpus manifest plus the template
  miner's configuration.** Builds with and without Drain3 are different corpora and coexist.
- **Slices are immutable and a build is all-or-nothing at the plan level:** every rung is checked
  for prior existence before any is written. A crash after the first write can still leave a
  smaller rung behind; there is no delete in the store port, so recovery is manual.
- **`bakeoff corpus verify` audits against the source**, because whole-session integrity and the
  native ratio cannot be judged from a subsample alone. It reports named rule violations
  (`RungsAreNested`, `SubsampleDrawsWholeUnits`, `AnomalyRatioIsNative`) and exits non-zero.
- **`bakeoff corpus fetch` never downloads.** It prints the source, the files to place, the
  registration steps and where they go under the data root. Real loaders, and real digests for
  `config/corpora.toml`, are written on the machine that holds the data.


## 18. Ground truth, as implemented in phase 2

Decisions taken where the protocol left the reading open. Each changes what "correct" means, so a
change here invalidates every number computed under the old reading.

**Gold** is `compute_gold(query, rung_events)` in `domain/gold.py`. It returns the gold event
identifiers in time order (ties broken by identifier) plus their groups.

- **POINT_LOOKUP** is every event of the rung the predicate matches. The evaluator
  (`domain/predicates.py`) is the only one: gold, the shortcut baselines and the text-to-query
  arm's validation call it. Comparisons are case-sensitive. An absent value (no template, no user)
  is the empty string, the way the store spells it, so it equals `""` and is unequal to anything
  else. `between` is inclusive at both ends, compares instants rather than text, and applies to
  the timestamp only; every timestamp bound must name its zone, and `contains` does not apply to a
  timestamp. `eq`, `ne` and `contains` take exactly one value. A predicate may name only fields
  from `NORMALISED_FIELD_NAMES`; anything else is refused when the condition is built.
- **PRECEDENT** is every attack event of any other run carrying one of the seed's step labels.
  The seed run is excluded (`PrecedentExcludesSeedRun`). Events group into incidents by
  (run, step), in order of first appearance.
- **CHAIN** is every attack-labelled event of the seed's run that the rung holds. `seed.step_labels`
  is the author's declaration of the steps, checked against the corpus (below) but not used to
  filter: a step the rung lacks is absent rather than missed, so a chain shrinks with the rung.
  Steps are the distinct labels, in order of first appearance. An incident that produced no log
  events is written as a seed with an empty `event_ids` and is a null query.
- The corpora's `run_id` and step labels are the only attack labels, so a benign event is never
  precedent and never part of a chain.

**Null queries.** An empty gold set is a null query and must abstain
(`NullQueryRequiresAbstention`). The converse holds too (`AbstentionRequiresNullQuery`): a query
that abstains must have an empty gold set at every rung it is used at, not only the smallest, and
an empty answer set. A query that becomes answerable at a larger rung is not null, whatever it
says. "Empty by accident" therefore means empty gold at some used rung with no abstention declared.

**Bedrock** is the anchor, the seed's events and the hard negatives. It is pinned into the smallest
rung the query is used at and reaches every larger one, and a unit is drawn whole, so pinning one
event pins its session or attack step.

- `subsample_preserving_anomaly_ratio` takes `pinned_from_rung` (unit to smallest rung). Every rung
  also carries the previous rung's units, so nesting holds however much bedrock a larger rung pins.
  When bedrock and the smaller rung's draw do not fit together, the build raises
  `RungUnreachableError`; the author raises the query's minimum rung or trims its bedrock. Nothing
  is dropped silently.
- The set of bedrock requirements is part of a slice's identity (a digest is folded into the
  manifest hash). Rungs pinned for another query set are a different corpus and are refused rather
  than judged. An empty set adds nothing, so builds made without `--queries` keep their identity.
- Only the bedrock is pinned. A POINT_LOOKUP's or a PRECEDENT's gold events are not: a query whose
  answer is absent at its minimum rung is reported by `gold validate` and its author fixes it,
  usually by making an answer event the anchor.

**Hard negatives.** At least `ground_truth.hard_negatives_per_query_minimum` distinct events, each
benign, absent from the gold set at every rung the query is used at, and sharing a host, user,
process, address, file hash or template with the anchor. An empty value names nothing.

**Class targets.** Counts are of independent seeds, not paraphrases (protocol 4.4). The enforced
floors are the protocol's minima: cases per class, null cases per class, answerable-malicious cases
per class, and the null share (`>=`). The 300 target is not enforced. The command line may lower the
three counts (resolution order, section 7) so a fixture can pass; the protocol file is never edited
for that.

**The split** (`domain/query_split.py`). Strata are (corpus, query class). Within a stratum the
sorted cluster identifiers are shuffled by a generator seeded from the protocol seed and the
stratum, and the first `round_half_up(share * clusters)` are tuning. The draw therefore depends on
neither input order nor any other stratum, and paraphrases (counted with their seed, never again)
always sit with it. It is stored per query in a small versioned JSON file
(`adapters/query_split_file.py`); `corpus`, `class` and `cluster_id` in it are for reviewers and are
not read back. `gold split` refuses to overwrite an existing file. `gold validate --split` checks
that the file covers exactly the queries written, that no cluster straddles it, and that redrawing
from the seed reproduces it, so a query added after the draw makes the split stale rather than
silently unassigned. Draw it after authoring is finished. The runner-side guard is
`require_selection_on_tuning_split`, which raises `SelectionSplitViolationError`; nothing calls it
until the runner exists.

**Named rules of `gold validate`**, each reported as `Rule: detail` and exit code 1:
`QueryIdsAreUnique`, `QueryNamesAnUnknownCorpus`, `ParaphraseNamesAnExistingSeed`,
`ParaphraseSharesSeedClassAndCorpus`, `MinimumRungIsABuiltRung`, `BedrockPresentAtMinimumRung`,
`AnchorMatchesEvent` (the anchor's `ts` equals the event's timestamp; the shortcut baseline ranks
by it), `SeedMatchesCorpusLabels` (each seed event carries the seed's run and one declared step,
and every declared step is covered unless the query abstains), `NullQueryRequiresAbstention`,
`AbstentionRequiresNullQuery`, `HardNegativesMeetMinimum`, `HardNegativeIsNotAnswer`,
`HardNegativeSharesAnchorEntity`, `ClassMeetsMinimumCaseCount`, `ClassMeetsMinimumNullCases`,
`ClassMeetsNullShareTarget`, `ClassMeetsMinimumAnswerableMalicious`, `SplitCoversEveryQuery`,
`SeedClusterNeverStraddlesSplit`, `SplitIsReproducibleFromSeed`. A query naming a corpus that is
declared but is not the one being validated is counted and reported as not validated; one naming a
corpus that nobody declared is a violation, so a typo cannot skip validation.

**The JSONL schema** is the one in protocol 4.3, read strictly: every key required, none extra.
Predicate fields are written `ts`, `host`, `user`, `process`, `src_ip`, `dst_ip`, or as the domain
spells them where the two agree (`message`, `severity`, `event_id`, `source_system`, `template_id`,
`file_hash`, `raw_line`). `eq`, `ne` and `contains` take one text value,
`in` and `between` a list. `corpus` is a key of `config/corpora.toml`. `hard_negative_ids` may be
empty on the wire and is then a violation, not a parse error, so it is reported with the rest.


## 19. Tier-1 retrieval, as implemented in phase 3

Decisions taken where phase 3 found the earlier phases under-specified. Each one is load-bearing
for more than one arm, which is why it is written here rather than inside the arm that forced it.

**An event carries its template, not only the template's identifier.** Two of the four render
profiles (`template_plus_params`, `template_only`) are made of the template text and the parameters
Drain3 pulled out of the line, and neither survived phase 1: the store kept `template_id` alone and
`annotate_with_templates` threw the rest away. They are now a structural field on
`NormalizedEvent` (`template: EventTemplate | None`, holding the text and the parameters) and two
columns on `EventRow`. A template identifier and its text are written and read together, enforced
at construction, because an identifier whose text is absent is indistinguishable from an event that
was never mined and would silently render as the empty string.

- `template` is structural, like `entities` and `labels`, so `NORMALISED_FIELD_NAMES` is unchanged
  and the authored predicate surface does not widen. The wire schema of section 18 is untouched.
- The text is stored per event rather than in a per-slice table of identifiers. The no-op miner
  gives every message the identifier `none` and its own text, so identifier-to-text is not a
  function and a side table would collapse the ablation's control arm into one template. Parquet
  dictionary-encodes the repetition, so ~10² distinct templates across 100k rows cost nothing.
- **Slices written before this are missing the columns and must be rebuilt.** A slice is immutable
  and there is no migration path by design.

**Rendering is one shared function with a named profile, and no arm renders its own text.** Two
protocol knobs decide what an indexed document says, and they are orthogonal, so `RenderProfile`
carries both rather than flattening them into one enumeration:

- `serialisation.event_rendering` — whether the normalised fields precede the raw line.
- `template_mining.index_use` — what template material is added: `raw`, `raw_plus_template`,
  `template_plus_params`, `template_only`. This is the P5 ablation ladder and is the reason the
  template had to be persisted.

Field order inside the rendered block is `NORMALISED_FIELD_NAMES`, so the one frozen tuple of
section 4 decides it and a renamed field cannot make the renderer and the store disagree.

**A retrieved document is not an event.** `chunking.index_unit` sweeps one event, an entity-session
window, and a fixed 25-line window, so a document covers one or many events while gold is always
event identifiers. The index ports therefore speak in `document_id`, and the arm expands a ranked
list of documents into a ranked list of events: each constituent event inherits its document's
score, an event reached by two documents keeps its best rank, and the expansion is cut to depth
afterwards, never before. Under the frozen `normalised_event` unit a document is one event and the
expansion is the identity, which is why this is cheap to hold from the first arm rather than
retrofitted at the third.

**Chunking is blind to labels; sampling is not.** Both cut session windows, and they share the
window rule (`group_into_session_windows`, the session key and the inactivity split) so that a
chunk cannot straddle a boundary the corpus build treats as indivisible. They may not share the
*unit* rule: `build_sampling_units` puts each labelled attack step in a unit of its own, which is
correct when drawing a rung and is contamination when building an index, because an attack step
would become exactly one chunk for no reason a retriever could have known. The chunker therefore
groups every event by session window alone and never reads `labels`.

**Arms receive their collaborators; they do not reach for them.** An `ArmFactory` took
`(protocol, options)`, which is enough to configure an arm and not enough to build one: every arm
needs the event store to read its slice, a clock to time itself, and most need an index. The
composition root now builds a frozen `ArmDependencies` and hands it to the factory, so
`build_arm(arm_id, dependencies, options)` is the whole registration contract and the Open/Closed
gate of section 6.4 still costs one file and one line. Index and model collaborators arrive as
factory callables rather than instances, because one arm builds one index per corpus slice and a
shared instance would carry the previous rung's documents into the next.

**The mode-R scorer is built in phase 3, not phase 4.** The phase 3 gate asks for every mode-R
metric per arm x rung x class, so the scorer and a minimal results table come forward with it;
significance testing and the sweep runner stay in phase 4. Decisions the metrics needed:

- **`ScoringRequest` carries gold sets, not gold identifiers.** `incident_recall_at_10` and
  `step_recall_at_k` count *groups* — one precedent incident, one chain step — and a flat set of
  identifiers cannot express them. Null queries are derived from the gold set being empty rather
  than listed separately, so the two cannot disagree.
- **A query with an empty gold set is left out of every recall-shaped metric.** It has nothing to
  recall, and scoring it zero would mark an arm down for the query having no answer. What null
  queries do measure is `null_score_margin`: how far their top score sits below the top score on
  answerable ones, which is what `generator.abstention_threshold` is calibrated on. Scores are
  comparable only inside one arm and cell, which is the only place that number is read.
- **Latency percentiles are nearest-rank**, so every latency reported is one that was measured.
- **Reciprocal rank is zero when nothing was found**, so a query with no hit lowers the mean
  instead of quietly leaving the denominator.
- **One table per corpus x class x rung**, named for the cell, with the depth mappings flattened to
  one column each: a results table with a nested column is a table nothing can group by.
- **The sink commits by rename.** Nothing reaches the disk until `commit`, which writes the
  manifest and every table into a staging directory and renames it. A sweep that died after three
  of nine cells would otherwise leave a run directory that reads cleanly and is missing two thirds
  of the comparison. A committed run is never overwritten.
