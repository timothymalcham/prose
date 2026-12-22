"""Orchestrator for running all or selected empirical benchmark suites."""

from __future__ import annotations

import time
from pathlib import Path

from prose_engine.benchmarks.adjudication import run_adjudication_benchmark
from prose_engine.benchmarks.adversarial_voice import run_adversarial_voice_benchmark
from prose_engine.benchmarks.cohesion import run_cohesion_benchmark
from prose_engine.benchmarks.dialect_fairness import run_dialect_fairness_benchmark
from prose_engine.benchmarks.loaders import load_authorship_jsonl, load_clear_readability_csv
from prose_engine.benchmarks.readability import run_readability_benchmark
from prose_engine.benchmarks.register import run_register_benchmark
from prose_engine.benchmarks.schemas import BenchmarkResult, BenchmarkSuiteReport
from prose_engine.benchmarks.surface import run_surface_benchmark

AVAILABLE_SUITES: tuple[str, ...] = (
    "surface_mechanics",
    "readability_processing_load",
    "cohesion_and_reference",
    "register_multidimensional",
    "adversarial_voice_and_longitudinal",
    "dialect_fairness_audit",
    "goal_adjudication_and_protection",
)


def run_benchmark_suite(
    suites: list[str] | tuple[str, ...] | None = None,
    *,
    spacy_model: str = "en_core_web_sm",
    clear_csv: str | Path | None = None,
    clear_limit: int | None = 200,
    authorship_jsonl: str | Path | None = None,
) -> BenchmarkSuiteReport:
    """Run all (or selected) dimension-by-dimension empirical benchmarks.

    Optionally plug in external datasets (`clear_csv` for the CLEAR readability
    corpus, `authorship_jsonl` for cross-topic authorship verification).
    """
    selected = list(suites) if suites else list(AVAILABLE_SUITES)
    unknown = [s for s in selected if s not in AVAILABLE_SUITES]
    if unknown:
        raise ValueError(f"Unknown benchmark suite(s): {unknown}. Available: {list(AVAILABLE_SUITES)}")

    t0 = time.perf_counter()
    results: list[BenchmarkResult] = []

    for name in selected:
        if name == "surface_mechanics":
            results.append(run_surface_benchmark(spacy_model=spacy_model))
        elif name == "readability_processing_load":
            if clear_csv is not None:
                items = load_clear_readability_csv(clear_csv, limit=clear_limit)
                results.append(run_readability_benchmark(spacy_model=spacy_model, items=items))
            else:
                results.append(run_readability_benchmark(spacy_model=spacy_model))
        elif name == "cohesion_and_reference":
            results.append(run_cohesion_benchmark(spacy_model=spacy_model))
        elif name == "register_multidimensional":
            results.append(run_register_benchmark(spacy_model=spacy_model))
        elif name == "adversarial_voice_and_longitudinal":
            if authorship_jsonl is not None:
                items = load_authorship_jsonl(authorship_jsonl)
                results.append(run_adversarial_voice_benchmark(spacy_model=spacy_model, authorship_items=items))
            else:
                results.append(run_adversarial_voice_benchmark(spacy_model=spacy_model))
        elif name == "dialect_fairness_audit":
            results.append(run_dialect_fairness_benchmark(spacy_model=spacy_model))
        elif name == "goal_adjudication_and_protection":
            results.append(run_adjudication_benchmark(spacy_model=spacy_model))

    total_dur = time.perf_counter() - t0
    return BenchmarkSuiteReport(
        spacy_model=spacy_model,
        all_passed=all(r.passed for r in results),
        total_duration_seconds=round(total_dur, 3),
        results=results,
    )
