# Prose Engine — Multi-Language Conformance Specification

This directory defines the **language-agnostic contract** for implementing the Prose Analysis Engine in any programming language (Python, Rust, TypeScript, Go, Swift, etc.).

Every implementation under `implementations/<lang>/` should honor these contracts so host applications can swap runtimes—or share serialized `WriterProfile` and `AnalysisReport` JSON across services—without losing fidelity or violating core design principles.

---

## 1. Core Architectural Invariants

All implementations MUST preserve the principles established in [deep-research-report.md](../deep-research-report.md):

1. **Strictly non-generative**: Never generate prose, rewrite user sentences, or call generative LLMs to produce critique. All feedback text MUST come from deterministic, goal-conditioned templates grounded in measured features.
2. **No scalar quality score**: Never collapse measurements into a single rating (e.g., `"clarity: 72/100"`). Always preserve the 10 separate dimensions, distributions, concrete spans, and tradeoffs.
3. **Five-tier evidence hierarchy**: Every `Observation` MUST be tagged with one of:
   - `high_constraint`
   - `strong_empirical_tendency`
   - `goal_conditioned_convention`
   - `voice_bearing_aesthetic`
   - `weak_or_contested` (must set `abstained: true`)
4. **Three simultaneous baselines**: Compare every analyzed text against:
   - **Self-baseline** (the writer's own prior corpus, stratified by `text_function` when $\ge 3$ matching texts exist)
   - **Goal-fit** (declared `WriterGoalProfile` + optional `SectionGoalOverride`)
   - **Reference bands** (`spec/reference_bands.json` — ranges, never a target centroid)
5. **Dialect & voice protection**:
   - Never flag standard-English agreement rules inside quoted character dialogue.
   - Abstain from dialect-sensitive agreement checks when `dialect` is not standardized edited English (`standard_us`, `standard_uk`, `standard_international`).
   - Honor `ProtectedFeature` entries unconditionally (`protected_by_writer: true`, `intentionality: "intentional"`).
6. **Privacy-by-design persistence**:
   - `store_raw_text` MUST default to `false`. When `false`, raw prose and verbatim text excerpts MUST NOT be persisted in storage or included in profile exports.
   - Writer profiles MUST be strictly isolated by `writer_id`, with support for project-level erasure (`delete_project`) and portable JSON export/import.

---

## 2. Canonical JSON Schemas & Shared Data

All schemas use **JSON Schema Draft 2020-12** and live in `spec/schemas/`:

| Schema File | Purpose |
|---|---|
| `writer_goal_profile.schema.json` | Writer intent, genre, audience, dialect policy, and protected features |
| `document_input.schema.json` | Input document, metadata, and optional hierarchical sections |
| `dimension_snapshot.schema.json` | Full 10-dimension measurement snapshot |
| `analysis_report.schema.json` | Complete output of analyzing a piece of prose |
| `writer_profile.schema.json` | Portable persisted writer state (interoperable across languages!) |
| `writer_understanding.schema.json` | Synthesized longitudinal & stylistic summary for a writer |
| `benchmark_suite_report.schema.json` | Standardized output format for the cross-language benchmark harness |

Shared deterministic resources that any implementation can load directly at build or runtime:

- [`spec/goal_presets.json`](goal_presets.json) — Curated starter goal profiles (`ya_fantasy`, `academic_history`, `literary_fiction`, `middle_grade`, `technical_nonfiction`, `personal_essay`)
- [`spec/reference_bands.json`](reference_bands.json) — Genre/register distributional bands (`band_low`, `typical_low`, `typical_high`, `band_high`)
- [`spec/lexicons.json`](lexicons.json) — Function words, discourse connectives by rhetorical relation, hedging/evidence markers, nominalization suffixes, concrete/sensory cues, and Biber verb sets

To regenerate these files after updating the reference implementation:

```bash
implementations/python/.venv/bin/python scripts/sync_spec.py
```

---

## 3. Required Public API Surface

Each language implementation should adapt naming to local idioms (`snake_case` in Python/Rust, `camelCase` in TypeScript/Swift, `PascalCase` in Go) while exposing equivalent operations:

- **Lifecycle & Goals**
  - `create_writer(writer_id, goal_profile, store_raw_text=false)`
  - `get_profile(writer_id)` / `update_goals(writer_id, goal_profile)`
  - `delete_project(writer_id, project_id)` / `delete_writer(writer_id)`
  - `export_writer_json(writer_id)` / `import_writer_json(raw_json)`
- **Analysis**
  - `analyze_stateless(text, goal_profile, metadata?, sections?) -> AnalysisReport`
  - `analyze(writer_id, text, metadata?, sections?, learn=true) -> AnalysisReport`
- **Writer Controls & Understanding**
  - `record_feedback(writer_id, pattern_key, action, context_function?, note?)`
  - `protect_feature(writer_id, feature_key, reason, scope="global")`
  - `get_writer_understanding(writer_id) -> WriterUnderstanding`

---

## 4. Conformance Benchmarks

A new implementation is considered **conformant** when it:

1. Validates its serialized `AnalysisReport`, `WriterProfile`, and `BenchmarkSuiteReport` outputs against `spec/schemas/*.schema.json`.
2. Passes all 7 shared benchmark suites using the canonical fixtures in `benchmarks/datasets/*.json`:
   - `surface_mechanics`: precision $\ge 0.85$, recall $\ge 0.85$, F1 $\ge 0.85$, clean-control FPR $\le 0.10$
   - `readability_processing_load`: Spearman $\rho \ge 0.60$ (MDD), $\ge 0.70$ (parse depth, lexical rarity, informational axis), CV $R^2 \ge 0.75$
   - `cohesion_and_reference`: cohesion ROC-AUC $\ge 0.90$, pronoun ambiguity P/R/F1 $\ge 0.80$
   - `register_multidimensional`: Biber axis ordering passes, 4-class CV macro-F1 $\ge 0.80$
   - `adversarial_voice_and_longitudinal`: cross-topic author AUC $\ge 0.85$, topic-confound AUC $\le 0.65$, voice-over-topic margin $\ge 0.25$, dialogue isolation passes, longitudinal recovery $= 1.00$
   - `dialect_fairness_audit`: non-standard dialect FPR $= 0.00$, variety disparity gap $\le 0.05$, AAVE protection rate $\ge 0.66$
   - `goal_adjudication_and_protection`: pass rate $= 1.00$
3. Can import a `WriterProfile` JSON exported by another implementation and produce consistent baseline comparisons.
