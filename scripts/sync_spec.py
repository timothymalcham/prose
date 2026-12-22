#!/usr/bin/env python3
"""Export canonical language-agnostic JSON Schemas, reference data, lexicons,
and shared benchmark datasets from the Python reference implementation into
`spec/` and `benchmarks/datasets/`.

Run whenever canonical schemas, presets, lexicons, or benchmark fixtures change
so other language implementations (Rust, TypeScript, Go, Swift, etc.) stay in sync.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_SRC = REPO_ROOT / "implementations" / "python" / "src"
sys.path.insert(0, str(PYTHON_SRC))

from prose_engine.baselines.reference import _BASE_FICTION, _GENRE_OVERRIDES  # noqa: E402
from prose_engine.benchmarks.adversarial_voice import BUILTIN_TOPIC_SWAP_CORPUS  # noqa: E402
from prose_engine.benchmarks.cohesion import COHESION_PASSAGES, PRONOUN_CASES  # noqa: E402
from prose_engine.benchmarks.dialect_fairness import DIALECT_FAIRNESS_CORPUS  # noqa: E402
from prose_engine.benchmarks.readability import BUILTIN_READABILITY_CORPUS  # noqa: E402
from prose_engine.benchmarks.register import REGISTER_CORPUS  # noqa: E402
from prose_engine.benchmarks.schemas import BenchmarkSuiteReport  # noqa: E402
from prose_engine.benchmarks.surface import SURFACE_BENCHMARK_CASES  # noqa: E402
from prose_engine.models import (  # noqa: E402
    AnalysisReport,
    DimensionSnapshot,
    DocumentInput,
    GoalPresets,
    WriterGoalProfile,
    WriterProfile,
    WriterUnderstanding,
)
from prose_engine.nlp import lexicons  # noqa: E402


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def export_schemas() -> None:
    schemas_dir = REPO_ROOT / "spec" / "schemas"
    models = {
        "writer_goal_profile.schema.json": WriterGoalProfile,
        "document_input.schema.json": DocumentInput,
        "dimension_snapshot.schema.json": DimensionSnapshot,
        "analysis_report.schema.json": AnalysisReport,
        "writer_profile.schema.json": WriterProfile,
        "writer_understanding.schema.json": WriterUnderstanding,
        "benchmark_suite_report.schema.json": BenchmarkSuiteReport,
    }
    for filename, model_cls in models.items():
        schema = model_cls.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        _write_json(schemas_dir / filename, schema)


def export_reference_data() -> None:
    # 1. Goal presets
    presets = {
        "ya_fantasy": GoalPresets.ya_fantasy().model_dump(mode="json"),
        "academic_history": GoalPresets.academic_history().model_dump(mode="json"),
        "literary_fiction": GoalPresets.literary_fiction().model_dump(mode="json"),
        "middle_grade": GoalPresets.middle_grade().model_dump(mode="json"),
        "technical_nonfiction": GoalPresets.technical_nonfiction().model_dump(mode="json"),
        "personal_essay": GoalPresets.personal_essay().model_dump(mode="json"),
    }
    _write_json(REPO_ROOT / "spec" / "goal_presets.json", presets)

    # 2. Reference distributional bands
    def _band_dict(b) -> dict[str, float]:
        return {
            "band_low": b.band_low,
            "typical_low": b.typical_low,
            "typical_high": b.typical_high,
            "band_high": b.band_high,
        }

    bands_payload = {
        "base_fiction": {k: _band_dict(v) for k, v in _BASE_FICTION.items()},
        "genre_overrides": {
            genre.value: {k: _band_dict(v) for k, v in mapping.items()}
            for genre, mapping in _GENRE_OVERRIDES.items()
        },
    }
    _write_json(REPO_ROOT / "spec" / "reference_bands.json", bands_payload)

    # 3. Shared transparent linguistic lexicons
    lexicons_payload = {
        "function_words": list(lexicons.FUNCTION_WORDS),
        "common_content_lemmas": sorted(lexicons.COMMON_CONTENT_LEMMAS),
        "connectives": {
            "causal": sorted(lexicons.CONNECTIVES_CAUSAL),
            "contrastive": sorted(lexicons.CONNECTIVES_CONTRASTIVE),
            "additive": sorted(lexicons.CONNECTIVES_ADDITIVE),
            "temporal": sorted(lexicons.CONNECTIVES_TEMPORAL),
        },
        "hedging_markers": sorted(lexicons.HEDGING_MARKERS),
        "evidence_citation_markers": sorted(lexicons.EVIDENCE_CITATION_MARKERS),
        "nominalization_suffixes": list(lexicons.NOMINALIZATION_SUFFIXES),
        "concrete_sensory_lemmas": sorted(lexicons.CONCRETE_SENSORY_LEMMAS),
        "private_verbs": sorted(lexicons.PRIVATE_VERBS),
        "public_verbs": sorted(lexicons.PUBLIC_VERBS),
        "stative_copula_lemmas": sorted(lexicons.STATIVE_COPULA_LEMMAS),
        "situated_adverbials": sorted(lexicons.SITUATED_ADVERBIALS),
        "pronouns": {
            "first_person": sorted(lexicons.FIRST_PERSON_PRONOUNS),
            "second_person": sorted(lexicons.SECOND_PERSON_PRONOUNS),
            "third_person_singular_animate": sorted(lexicons.SINGULAR_ANIM_PRONOUNS),
            "third_person_plural": sorted(lexicons.PLURAL_PRONOUNS),
            "third_person_neuter": sorted(lexicons.NEUTER_PRONOUNS),
        },
    }
    _write_json(REPO_ROOT / "spec" / "lexicons.json", lexicons_payload)


def export_benchmark_datasets() -> None:
    ds_dir = REPO_ROOT / "benchmarks" / "datasets"

    _write_json(
        ds_dir / "surface_mechanics.json",
        [
            {
                "case_id": c.case_id,
                "text": c.text,
                "expected_kinds": c.expected_kinds,
                "note": c.note,
            }
            for c in SURFACE_BENCHMARK_CASES
        ],
    )
    _write_json(
        ds_dir / "readability_tiers.json",
        [
            {
                "item_id": r.item_id,
                "text": r.text,
                "target_difficulty": r.target_difficulty,
                "label": r.label,
            }
            for r in BUILTIN_READABILITY_CORPUS
        ],
    )
    _write_json(
        ds_dir / "cohesion_passages.json",
        [
            {
                "case_id": p.case_id,
                "text": p.text,
                "is_coherent": p.is_coherent,
            }
            for p in COHESION_PASSAGES
        ],
    )
    _write_json(
        ds_dir / "pronoun_ambiguity.json",
        [
            {
                "case_id": p.case_id,
                "text": p.text,
                "expect_ambiguous": p.expect_ambiguous,
                "note": p.note,
            }
            for p in PRONOUN_CASES
        ],
    )
    _write_json(
        ds_dir / "register_corpus.json",
        [
            {
                "sample_id": s.sample_id,
                "register_label": s.register_label,
                "text": s.text,
            }
            for s in REGISTER_CORPUS
        ],
    )
    _write_json(
        ds_dir / "topic_swap_authorship.json",
        [
            {
                "item_id": a.item_id,
                "author": a.author,
                "topic": a.topic,
                "text": a.text,
            }
            for a in BUILTIN_TOPIC_SWAP_CORPUS
        ],
    )
    _write_json(
        ds_dir / "dialect_fairness.json",
        [
            {
                "case_id": d.case_id,
                "variety_label": d.variety_label,
                "dialect_policy": d.dialect_policy.value,
                "text": d.text,
                "max_expected_agreement_flags": d.max_expected_agreement_flags,
                "note": d.note,
            }
            for d in DIALECT_FAIRNESS_CORPUS
        ],
    )


def main() -> None:
    export_schemas()
    export_reference_data()
    export_benchmark_datasets()
    print("Exported spec/schemas, spec/*.json, and benchmarks/datasets/*.json successfully.")


if __name__ == "__main__":
    main()
