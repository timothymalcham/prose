# prose_engine (Python Reference Implementation)

The reference Python implementation of the voice-preserving, non-generative prose analysis engine, built on `spacy`, `scikit-learn`, `numpy`, `scipy`, and `pydantic`.

Conforms to the shared multi-language contract in [`../../spec/CONFORMANCE.md`](../../spec/CONFORMANCE.md).

## Installation

```bash
cd implementations/python
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

To install directly from another Python project:

```bash
pip install /path/to/prose/implementations/python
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
payload = report.to_dict()  # Conforms to spec/schemas/analysis_report.schema.json
```

## Testing & Benchmarks

```bash
pytest -v
ruff check src tests
prose-engine benchmark --fail-on-regression
```

External dataset support:

```bash
python -m prose_engine.benchmarks --clear-csv path/to/clear_corpus.csv --json --out report.json
```
