# prose_engine

A **voice-preserving, strictly non-generative Python prose analysis and longitudinal writer-modeling library** designed to be dropped into writing editors, web apps, notebooks, and research tools.

Grounded in empirical stylistics, register linguistics (Biber), readability research, and topic-resistant stylometry (see [deep-research-report.md](deep-research-report.md)), `prose_engine` acts as an **instrument panel for prose** rather than an automated critic or text rewriter.

## Core Design Principles

- **No single "quality score"**: Measures **10 separate prose dimensions** (surface correctness, lexical profile, syntax, reference & cohesion, discourse organization, rhythm & cadence, figurative/foregrounded language, narrative delivery, multidimensional register, and topic-resistant voice/idiolect) and preserves distributions, spans, and tradeoffs.
- **Five-tier evidence hierarchy**: Separates `high_constraint` mechanics from `strong_empirical_tendency` processing load, `goal_conditioned_convention`, `voice_bearing_aesthetic`, and `weak_or_contested` inferences (where the engine explicitly abstains).
- **Goal-conditioned interpretation**: The exact same syntactic or lexical pattern renders different contextual feedback for a fast-paced YA fantasy novel, a PhD historical treatise, or voice-forward literary fiction.
- **Three simultaneous baselines**: Compares every passage against (1) **the writer's own evolving baseline**, (2) **their declared communicative goals**, and (3) **goal-conditioned reference bands** (ranges, never a centroid to conform to).
- **Non-generative ML & longitudinal learning**: Uses `spacy`, `scikit-learn`, `numpy`, and `scipy` (IsolationForest anomaly detection, silhouette-selected KMeans stylistic mode discovery, Burrows' Delta + regularized logistic regression for topic-resistant voice stability, and Spearman/change-point longitudinal tracking) to distinguish **stable signatures**, **controlled range**, **recent experiments**, and **possible regressions**.
- **Writer controls & dialect respect**: Writers can mark patterns intentional, protect voice features from normalization, and set explicit dialect policies so community grammar is never mislabeled as error.
- **Privacy-first pluggable persistence**: Ships with `SQLiteStore` and `InMemoryStore` plus portable JSON export/import. Raw prose is **not stored by default** (`store_raw_text=False`).

## Installation

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

## Quick Start

```python
from prose_engine import (
    DocumentMetadata,
    FeedbackAction,
    GoalPresets,
    ProseEngine,
    SQLiteStore,
    TextFunction,
)

# 1. Initialize with local SQLite (or InMemoryStore / custom ProfileStore)
engine = ProseEngine(store=SQLiteStore("writers.sqlite"))

# 2. Define a writer and their goals (preset, custom profile, or plain English)
engine.create_writer(
    "aria",
    goal_profile="I'm a new writer who wants to become a published author writing Young Adult Fantasy.",
)

# 3. Analyze drafts as they write (hierarchically + updating their evolving model)
report = engine.analyze(
    "aria",
    text="...",
    metadata=DocumentMetadata(
        project_id="crown-of-ash",
        title="Chapter 1",
        text_function=TextFunction.ACTION,
    ),
)

for obs in report.observations:
    print(obs.title, obs.evidence_class.value, obs.intentionality.value)
    print(" ", obs.summary)

# 4. Capture writer controls (learns preferences without normalizing voice)
engine.record_feedback(
    "aria",
    pattern_key="syntax.fragments",
    action=FeedbackAction.MARK_INTENTIONAL,
    context_function="action",
)
engine.protect_feature(
    "aria",
    feature_key="foregrounding.stylistic_devices",
    reason="Sentence-initial conjunctions are part of my narrator's cadence.",
)

# 5. Inspect what the engine has learned over time
understanding = engine.get_writer_understanding("aria")
print(understanding.narrative_summary)
```

### Stateless Drop-In Mode

```python
from prose_engine import GoalPresets, ProseEngine

engine = ProseEngine()
report = engine.analyze_stateless(
    text="...",
    goal_profile=GoalPresets.academic_history(),
)
payload = report.to_dict()  # Fully JSON-serializable for web APIs
```

### Empirical Benchmark & Fairness Harness

Validate every analyzer dimension by dimension (surface P/R/F1, readability processing-load correlation, cohesion ROC-AUC & pronoun ambiguity, Biber register ordering, adversarial cross-topic voice confounding, dialect fairness audit, and goal-conditioned adjudication):

```bash
# Run all 7 benchmark suites as Markdown (or --json for CI tracking)
prose-engine benchmark --fail-on-regression

# Plug in external corpora (e.g., CLEAR readability CSV or cross-topic authorship JSONL)
python -m prose_engine.benchmarks --clear-csv path/to/clear_corpus.csv --json --out report.json
```
