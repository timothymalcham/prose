"""Dimension-by-dimension empirical benchmark & fairness audit harness."""

from prose_engine.benchmarks.adjudication import run_adjudication_benchmark
from prose_engine.benchmarks.adversarial_voice import run_adversarial_voice_benchmark
from prose_engine.benchmarks.cohesion import run_cohesion_benchmark
from prose_engine.benchmarks.dialect_fairness import run_dialect_fairness_benchmark
from prose_engine.benchmarks.loaders import (
    AuthorshipItem,
    ReadabilityItem,
    load_authorship_jsonl,
    load_clear_readability_csv,
)
from prose_engine.benchmarks.readability import run_readability_benchmark
from prose_engine.benchmarks.register import run_register_benchmark
from prose_engine.benchmarks.runner import AVAILABLE_SUITES, run_benchmark_suite
from prose_engine.benchmarks.schemas import (
    BenchmarkResult,
    BenchmarkSuiteReport,
    CaseDiagnostic,
    MetricCheck,
)
from prose_engine.benchmarks.surface import run_surface_benchmark

__all__ = [
    "AVAILABLE_SUITES",
    "AuthorshipItem",
    "BenchmarkResult",
    "BenchmarkSuiteReport",
    "CaseDiagnostic",
    "MetricCheck",
    "ReadabilityItem",
    "load_authorship_jsonl",
    "load_clear_readability_csv",
    "run_adjudication_benchmark",
    "run_adversarial_voice_benchmark",
    "run_benchmark_suite",
    "run_cohesion_benchmark",
    "run_dialect_fairness_benchmark",
    "run_readability_benchmark",
    "run_register_benchmark",
    "run_surface_benchmark",
]
