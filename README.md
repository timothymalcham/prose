# Prose — Multi-Language Prose Analysis Engine

A **voice-preserving, strictly non-generative prose analysis and longitudinal writer-modeling engine** structured as a multi-language monorepo so the same architecture, JSON schemas, linguistic resources, and empirical benchmarks can power drop-in libraries in Python, Rust, TypeScript, Go, Swift, and beyond.

Grounded in empirical stylistics, register linguistics (Biber), readability research, and topic-resistant stylometry (see [deep-research-report.md](deep-research-report.md)), the engine operates as an **instrument panel for prose** rather than an automated critic or text rewriter.

## Repository Structure

```text
prose/
├── deep-research-report.md          # Theoretical & empirical research foundation
├── spec/                            # Language-agnostic contract & shared data
│   ├── CONFORMANCE.md               # Rules, API surface, and benchmark gates for all ports
│   ├── schemas/*.schema.json        # Canonical JSON Schema (Draft 2020-12) contracts
│   ├── goal_presets.json            # Shared starter writer goal profiles
│   ├── reference_bands.json         # Shared genre/register distributional bands
│   └── lexicons.json                # Shared transparent linguistic lexicons
├── benchmarks/                      # Shared cross-language evaluation fixtures
│   ├── README.md
│   └── datasets/*.json              # 7 canonical benchmark & fairness audit datasets
├── implementations/                 # Language-specific drop-in libraries
│   ├── README.md
│   └── python/                      # Reference implementation (`prose_engine`)
└── scripts/
    └── sync_spec.py                 # Exports spec/ and benchmarks/datasets/ from reference impl
```

## Core Design Principles

- **No single "quality score"**: Measures **10 separate prose dimensions** (surface correctness, lexical profile, syntax, reference & cohesion, discourse organization, rhythm & cadence, figurative/foregrounded language, narrative delivery, multidimensional register, and topic-resistant voice/idiolect) and preserves distributions, spans, and tradeoffs.
- **Five-tier evidence hierarchy**: Separates `high_constraint` mechanics from `strong_empirical_tendency` processing load, `goal_conditioned_convention`, `voice_bearing_aesthetic`, and `weak_or_contested` inferences (explicit abstention).
- **Goal-conditioned interpretation**: The same syntactic or lexical pattern renders different contextual feedback for fast-paced YA fantasy, a PhD historical treatise, or voice-forward literary fiction.
- **Three simultaneous baselines**: Compares every draft against (1) **the writer's own evolving corpus**, (2) **their declared communicative goals**, and (3) **goal-conditioned reference bands**.
- **Non-generative ML & longitudinal learning**: Discovers recurring stylistic modes, detects baseline departures, tracks cross-topic voice stability, and distinguishes **stable signatures**, **controlled range**, **recent experiments**, and **possible regressions**.
- **Dialect fairness & privacy-by-design**: Explicit dialect policies prevent mislabeling community grammar as error; raw prose is never persisted by default (`store_raw_text=false`).

## Implementations

| Language | Package | Location | Status |
|---|---|---|---|
| **Python** | `prose-engine` (`import prose_engine`) | [`implementations/python/`](implementations/python/) | Reference implementation (passing all 7 benchmark suites) |

See [`implementations/README.md`](implementations/README.md) and [`spec/CONFORMANCE.md`](spec/CONFORMANCE.md) to add a new language implementation (e.g., Rust, TypeScript, Go, or Swift).

## Running the Python Reference Implementation

```bash
cd implementations/python
.venv/bin/python -m pytest -v
.venv/bin/python -m prose_engine.benchmarks --fail-on-regression
```
