"""Schemas for dimension-by-dimension empirical benchmark evaluation.

Never collapses benchmark results into a single opaque overall score; each
prose dimension, adversarial confound test, and dialect fairness audit reports
its own targeted statistical metrics and explicit pass/fail thresholds.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class MetricCheck(BaseModel):
    """A single quantitative benchmark metric with an optional pass threshold."""

    name: str
    value: float
    threshold: float | None = None
    comparator: str = ">="  # ">=" | "<=" | ">" | "<"
    passed: bool = True
    unit: str = ""
    note: str = ""


class CaseDiagnostic(BaseModel):
    """Detailed diagnostic record for a single benchmark example."""

    case_id: str
    passed: bool
    expected: dict[str, Any] = Field(default_factory=dict)
    observed: dict[str, Any] = Field(default_factory=dict)
    detail: str = ""


class BenchmarkResult(BaseModel):
    """Structured result for one validation dimension or adversarial audit."""

    suite_name: str
    dimension: str
    description: str
    sample_count: int
    duration_seconds: float
    passed: bool
    checks: list[MetricCheck] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[CaseDiagnostic] = Field(default_factory=list)


class BenchmarkSuiteReport(BaseModel):
    """Aggregate report across all executed benchmarks (preserving per-dimension results)."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    spacy_model: str = "en_core_web_sm"
    all_passed: bool
    total_duration_seconds: float
    results: list[BenchmarkResult] = Field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    def to_markdown(self) -> str:
        lines = [
            "# prose_engine Empirical Benchmark Report",
            "",
            f"- **Generated:** {self.generated_at.isoformat()}",
            f"- **spaCy model:** `{self.spacy_model}`",
            f"- **Status:** {'PASS' if self.all_passed else 'FAIL'}",
            f"- **Total runtime:** {self.total_duration_seconds:.2f}s",
            "",
            "| Benchmark | Dimension | Samples | Status | Key Metrics |",
            "|---|---|---:|---|---|",
        ]
        for res in self.results:
            status = "PASS" if res.passed else "FAIL"
            key_m = ", ".join(
                f"{c.name}={c.value:.3f}" + (f" ({c.comparator}{c.threshold})" if c.threshold is not None else "")
                for c in res.checks[:4]
            )
            lines.append(
                f"| `{res.suite_name}` | {res.dimension} | {res.sample_count} | {status} | {key_m} |"
            )

        lines.append("")
        for res in self.results:
            lines.append(f"## {res.suite_name} ({'PASS' if res.passed else 'FAIL'})")
            lines.append(f"*{res.description}*")
            lines.append("")
            for chk in res.checks:
                mark = "PASS" if chk.passed else "FAIL"
                thresh = f" (target {chk.comparator} {chk.threshold})" if chk.threshold is not None else ""
                note = f" — {chk.note}" if chk.note else ""
                lines.append(f"- [{mark}] **{chk.name}**: `{chk.value:.4f}`{thresh}{note}")
            failed_diags = [d for d in res.diagnostics if not d.passed]
            if failed_diags:
                lines.append("")
                lines.append(f"Failed cases ({len(failed_diags)}):")
                for d in failed_diags[:5]:
                    lines.append(f"  - `{d.case_id}`: {d.detail}")
            lines.append("")

        return "\n".join(lines).strip() + "\n"


def make_check(
    name: str,
    value: float,
    threshold: float | None = None,
    comparator: str = ">=",
    unit: str = "",
    note: str = "",
) -> MetricCheck:
    """Create a MetricCheck and evaluate pass/fail cleanly."""
    passed = True
    if threshold is not None:
        if comparator == ">=":
            passed = value >= threshold
        elif comparator == "<=":
            passed = value <= threshold
        elif comparator == ">":
            passed = value > threshold
        elif comparator == "<":
            passed = value < threshold
    return MetricCheck(
        name=name,
        value=round(float(value), 4),
        threshold=threshold,
        comparator=comparator,
        passed=passed,
        unit=unit,
        note=note,
    )
