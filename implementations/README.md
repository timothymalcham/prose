# Implementations

Each subdirectory holds a self-contained implementation of the Prose Analysis Engine conforming to [`spec/CONFORMANCE.md`](../spec/CONFORMANCE.md).

| Language | Directory | Status | NLP / ML Stack | Persistence |
|---|---|---|---|---|
| **Python** | [`python/`](python/) | Reference implementation | `spacy`, `scikit-learn`, `numpy`, `scipy`, `pydantic` | `SQLiteStore`, `InMemoryStore`, JSON export/import |

## Adding a New Implementation

To port `prose_engine` to another language (e.g., `rust/`, `typescript/`, `go/`, `swift/`):

1. Create `implementations/<language>/` with that ecosystem's standard project layout (`Cargo.toml`, `package.json`, `go.mod`, etc.).
2. Generate or define types conforming to `spec/schemas/*.schema.json`.
3. Load shared reference tables from `spec/lexicons.json`, `spec/reference_bands.json`, and `spec/goal_presets.json`.
4. Implement a benchmark runner reading `benchmarks/datasets/*.json` and outputting `benchmark_suite_report.schema.json`.
5. Verify all conformance checks listed in [`spec/CONFORMANCE.md`](../spec/CONFORMANCE.md) and update the table above.
