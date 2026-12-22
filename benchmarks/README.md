# Shared Cross-Language Benchmarks

`benchmarks/datasets/` contains the canonical, language-agnostic JSON evaluation fixtures used to validate every implementation under `implementations/<lang>/` against the same ground truth.

## Datasets

| File | Suite | Description |
|---|---|---|
| `datasets/surface_mechanics.json` | `surface_mechanics` | Positive surface error cases + hard clean controls (`had had`, coordinated subjects, collective nouns, dialogue) |
| `datasets/readability_tiers.json` | `readability_processing_load` | 15 passages spanning 5 human readability tiers (Middle Grade → Academic Specialist) |
| `datasets/cohesion_passages.json` | `cohesion_and_reference` | Coherent vs. topic-broken multi-sentence passages |
| `datasets/pronoun_ambiguity.json` | `cohesion_and_reference` | Competing-antecedent pronoun positives + single-referent & pleonastic `it` controls |
| `datasets/register_corpus.json` | `register_multidimensional` | 4-register corpus (Academic History, Technical, Literary Fiction, YA Action/Dialogue) |
| `datasets/topic_swap_authorship.json` | `adversarial_voice_and_longitudinal` | 3 distinct authorial voices × 4 unrelated topics for adversarial topic-confound testing |
| `datasets/dialect_fairness.json` | `dialect_fairness_audit` | Standardized US/UK, AAVE, Regional/Colloquial, Scots/Northern, and dialogue-embedded dialect passages |

Every implementation's benchmark runner should emit JSON conforming to [`spec/schemas/benchmark_suite_report.schema.json`](../spec/schemas/benchmark_suite_report.schema.json) so metrics and runtimes can be compared directly across languages.
