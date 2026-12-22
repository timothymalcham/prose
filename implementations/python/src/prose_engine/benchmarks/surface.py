"""Benchmark 1: Surface mechanics precision, recall, F1, and false-positive rate.

Evaluates surface correctness detection against positive ground-truth error
cases (duplicate tokens, malformed punctuation, internal naming drift, and
standard-English agreement mismatches) as well as challenging clean controls
(legitimate reduplications, coordinated subjects, collective nouns, dialogue).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from prose_engine.analyzers.surface import analyze_surface
from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.models.goals import DialectVariety, WriterGoalProfile
from prose_engine.nlp.pipeline import parse_document


@dataclass(frozen=True)
class SurfaceCase:
    case_id: str
    text: str
    expected_kinds: dict[str, int]  # kind -> expected count (>=1 means positive, empty means clean)
    note: str = ""


SURFACE_BENCHMARK_CASES: tuple[SurfaceCase, ...] = (
    # --- Positive cases ---
    SurfaceCase(
        "dup_simple",
        "She crossed the the wooden bridge before dusk settled over the valley.",
        {"duplicate_token": 1},
        "Immediate accidental duplicate determiner.",
    ),
    SurfaceCase(
        "dup_double",
        "The sentry watched from from the tower while iron gates closed in in the courtyard.",
        {"duplicate_token": 2},
        "Two separate accidental duplicate words.",
    ),
    SurfaceCase(
        "punct_double_comma",
        "He paused near the archway,, listening for boots on the wet cobbles.",
        {"malformed_punctuation": 1},
        "Doubled comma.",
    ),
    SurfaceCase(
        "punct_unmatched_paren",
        "The treatise cited three regional charters (two from the northern archive without naming the scribe.",
        {"malformed_punctuation": 1},
        "Unclosed parenthesis.",
    ),
    SurfaceCase(
        "punct_space_before",
        "Mara stepped inside the hall , holding the lantern high.",
        {"malformed_punctuation": 1},
        "Unexpected space before comma.",
    ),
    SurfaceCase(
        "naming_drift_person",
        "Kaelen drew his cloak tighter around his shoulders. Hours later, Kaelan reached the harbor gate.",
        {"naming_inconsistency": 1},
        "Edit-distance-1 character name drift.",
    ),
    SurfaceCase(
        "naming_drift_place",
        "Merchants sailed from Aldermere at dawn. By winter, Aldermare had frozen solid.",
        {"naming_inconsistency": 1},
        "Edit-distance-1 place name drift.",
    ),
    SurfaceCase(
        "agree_pronoun_plural",
        "They was crossing the ridge when the fog lifted.",
        {"agreement_mismatch": 1},
        "Plural pronoun with singular auxiliary.",
    ),
    SurfaceCase(
        "agree_pronoun_singular",
        "He were carrying the sealed ledger across the courtyard.",
        {"agreement_mismatch": 1},
        "Singular pronoun with plural auxiliary.",
    ),
    SurfaceCase(
        "agree_noun_plural",
        "The lanterns flickers along the wet stone parapet.",
        {"agreement_mismatch": 1},
        "Plural noun subject with 3sg verb.",
    ),
    # --- Clean / hard negative controls (must NOT be flagged!) ---
    SurfaceCase(
        "ctrl_legit_had_had",
        "She realized that he had had enough time to finish the draft.",
        {},
        "Legitimate 'had had' reduplication.",
    ),
    SurfaceCase(
        "ctrl_legit_that_that",
        "The historian argued that that treaty lacked parliamentary ratification.",
        {},
        "Legitimate 'that that' complementizer + demonstrative.",
    ),
    SurfaceCase(
        "ctrl_coordinated_subject",
        "Mara and Kaelen were waiting beside the locked timber gate.",
        {},
        "Coordinated singular subjects taking plural auxiliary.",
    ),
    SurfaceCase(
        "ctrl_collective_and_uncountable",
        "The news was unsettling, and the people were gathering near the fountain.",
        {},
        "'news' (singular) and 'people' (plural) must not false-positive.",
    ),
    SurfaceCase(
        "ctrl_dialogue_colloquial",
        '"They was already gone by sunrise," the ferryman muttered. "He were never coming back."',
        {},
        "Non-standard grammar inside quoted dialogue must not be policed.",
    ),
    SurfaceCase(
        "ctrl_clean_academic",
        "Provincial magistrates maintained detailed tax ledgers (spanning forty years) and submitted annual summaries to the ministry.",
        {},
        "Balanced parentheses and formal academic syntax.",
    ),
    SurfaceCase(
        "ctrl_distinct_short_names",
        "Sara spoke with Tara outside the library while Mark waited near Mary.",
        {},
        "Short distinct real names (<5 chars) should not trigger false naming drift.",
    ),
    SurfaceCase(
        "ctrl_ellipses_and_modals",
        "He could walk all night... They might reach the river before dawn.",
        {},
        "Modal auxiliaries and ellipses.",
    ),
)


def run_surface_benchmark(
    spacy_model: str = "en_core_web_sm",
    cases: tuple[SurfaceCase, ...] = SURFACE_BENCHMARK_CASES,
) -> BenchmarkResult:
    t0 = time.perf_counter()
    goal = WriterGoalProfile(dialect=DialectVariety.STANDARD_US)

    tp = 0
    fp = 0
    fn = 0
    clean_total = 0
    clean_fp_cases = 0
    per_kind_tp: dict[str, int] = {}
    per_kind_fp: dict[str, int] = {}
    per_kind_fn: dict[str, int] = {}
    diagnostics: list[CaseDiagnostic] = []

    for case in cases:
        parsed = parse_document(case.text, model_name=spacy_model)
        metrics = analyze_surface(parsed, goal=goal)

        observed_counts: dict[str, int] = {}
        for issue in metrics.issues:
            observed_counts[issue.kind] = observed_counts.get(issue.kind, 0) + 1

        all_kinds = set(case.expected_kinds.keys()) | set(observed_counts.keys())
        case_ok = True
        for kind in all_kinds:
            exp = case.expected_kinds.get(kind, 0)
            obs = observed_counts.get(kind, 0)
            matched = min(exp, obs)
            extra = max(0, obs - exp)
            missed = max(0, exp - obs)
            tp += matched
            fp += extra
            fn += missed
            per_kind_tp[kind] = per_kind_tp.get(kind, 0) + matched
            per_kind_fp[kind] = per_kind_fp.get(kind, 0) + extra
            per_kind_fn[kind] = per_kind_fn.get(kind, 0) + missed
            if extra > 0 or missed > 0:
                case_ok = False

        if not case.expected_kinds:
            clean_total += 1
            if observed_counts:
                clean_fp_cases += 1

        diagnostics.append(
            CaseDiagnostic(
                case_id=case.case_id,
                passed=case_ok,
                expected=dict(case.expected_kinds),
                observed=observed_counts,
                detail=case.note if case_ok else f"Expected {case.expected_kinds}, got {observed_counts}",
            )
        )

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    clean_fpr = clean_fp_cases / clean_total if clean_total else 0.0

    checks = [
        make_check("precision", precision, threshold=0.85, comparator=">="),
        make_check("recall", recall, threshold=0.85, comparator=">="),
        make_check("f1", f1, threshold=0.85, comparator=">="),
        make_check("clean_control_fpr", clean_fpr, threshold=0.10, comparator="<="),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="surface_mechanics",
        dimension="surface",
        description="Precision, recall, F1, and clean-control false-positive rate on mechanical surface flags.",
        sample_count=len(cases),
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "per_kind_tp": per_kind_tp,
            "per_kind_fp": per_kind_fp,
            "per_kind_fn": per_kind_fn,
        },
        diagnostics=diagnostics,
    )
