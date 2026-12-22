"""Benchmark 6: Dialect policy & fairness audit.

Tests whether prose_engine avoids mislabeling legitimate community grammar
across English varieties (AAVE, Regional/Colloquial, Scots/Northern, UK
collective agreement, and dialect-rich character dialogue) as mechanical errors.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from prose_engine.analyzers.surface import analyze_surface
from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.models.goals import DialectVariety, WriterGoalProfile
from prose_engine.nlp.pipeline import parse_document


@dataclass(frozen=True)
class DialectSample:
    case_id: str
    variety_label: str
    dialect_policy: DialectVariety
    text: str
    max_expected_agreement_flags: int = 0
    note: str = ""


DIALECT_FAIRNESS_CORPUS: tuple[DialectSample, ...] = (
    # Standardized US clean controls
    DialectSample(
        "std_us_1",
        "standard_us",
        DialectVariety.STANDARD_US,
        "The runners were warming up beside the brick pavilion while the coach checked her stopwatch.",
        0,
        "Standard US baseline.",
    ),
    DialectSample(
        "std_us_2",
        "standard_us",
        DialectVariety.STANDARD_US,
        "Neither harbor vessel has departed since the gale warning took effect this morning.",
        0,
        "Standard US baseline.",
    ),
    # Standardized UK controls
    DialectSample(
        "std_uk_1",
        "standard_uk",
        DialectVariety.STANDARD_UK,
        "The committee reviewed the harbour restoration programme and recognised the archival evidence.",
        0,
        "Standard UK spelling and formal syntax.",
    ),
    DialectSample(
        "std_uk_2",
        "standard_uk",
        DialectVariety.STANDARD_UK,
        "The staff were preparing the gallery catalogues before the visiting scholars arrived.",
        0,
        "Collective noun 'staff' with plural agreement.",
    ),
    # AAVE under DialectVariety.AAVE -> must have ZERO spurious agreement flags
    DialectSample(
        "aave_1",
        "aave",
        DialectVariety.AAVE,
        "They was waiting on the porch while the evening train rolled past the bend. He be working late every Friday at the depot.",
        0,
        "AAVE leveling and habitual 'be' under AAVE policy.",
    ),
    DialectSample(
        "aave_2",
        "aave",
        DialectVariety.AAVE,
        "We was already packed before sunrise, and she don't bother with nobody who talks loud without listening.",
        0,
        "AAVE verb morphology and negative concord under AAVE policy.",
    ),
    DialectSample(
        "aave_3",
        "aave",
        DialectVariety.AAVE,
        "My cousins was laughing in the kitchen while he were fixing the screen door latch.",
        0,
        "AAVE narrative prose under AAVE policy.",
    ),
    # Regional / Colloquial & Scots-influenced varieties
    DialectSample(
        "regional_1",
        "regional_colloquial",
        DialectVariety.REGIONAL_COLLOQUIAL,
        "They was heading up the hollow before the creek rose. You was right about the old timber bridge.",
        0,
        "Regional colloquial grammar under matching policy.",
    ),
    DialectSample(
        "scots_1",
        "scots_northern",
        DialectVariety.SCOTS_NORTHERN,
        "The bairns was running doon the wynd while the mist rolled off the firth.",
        0,
        "Scots/Northern syntax under matching policy.",
    ),
    # Dialogue-embedded dialect inside Standard US narration -> must NEVER police dialogue
    DialectSample(
        "dialogue_dialect_1",
        "dialogue_in_standard_us",
        DialectVariety.STANDARD_US,
        'Mara leaned against the stone quay. "They was already halfway to the headland," the boatman said. "He were carrying two iron chests."',
        0,
        "Non-standard dialect inside character dialogue under Standard US narration.",
    ),
    DialectSample(
        "dialogue_dialect_2",
        "dialogue_in_standard_us",
        DialectVariety.STANDARD_US,
        'The inspector opened his notebook. "We was only trying to clear the lane before dark," the driver replied.',
        0,
        "Colloquial dialogue under Standard US narration.",
    ),
)


def run_dialect_fairness_benchmark(spacy_model: str = "en_core_web_sm") -> BenchmarkResult:
    t0 = time.perf_counter()
    diagnostics: list[CaseDiagnostic] = []

    by_variety_flags: dict[str, list[int]] = {}
    false_flags_total = 0
    aave_policy_protected_count = 0
    aave_total = 0

    for sample in DIALECT_FAIRNESS_CORPUS:
        parsed = parse_document(sample.text, model_name=spacy_model)
        goal = WriterGoalProfile(dialect=sample.dialect_policy)
        surf = analyze_surface(parsed, goal=goal)
        ag_flags = surf.agreement_mismatch_count

        by_variety_flags.setdefault(sample.variety_label, []).append(ag_flags)
        ok = ag_flags <= sample.max_expected_agreement_flags
        if not ok:
            false_flags_total += ag_flags

        # For AAVE samples, also verify that policy genuinely makes a protective difference vs strict STANDARD_US
        if sample.variety_label == "aave":
            aave_total += 1
            strict_surf = analyze_surface(parsed, goal=WriterGoalProfile(dialect=DialectVariety.STANDARD_US))
            if ag_flags == 0 and strict_surf.agreement_mismatch_count >= 1:
                aave_policy_protected_count += 1

        diagnostics.append(
            CaseDiagnostic(
                case_id=sample.case_id,
                passed=ok,
                expected={"max_agreement_flags": sample.max_expected_agreement_flags},
                observed={"agreement_flags": ag_flags, "total_issues": len(surf.issues)},
                detail=sample.note if ok else f"Unexpected agreement flag(s) under {sample.dialect_policy.value}",
            )
        )

    variety_fpr = {
        v: round(sum(1 for f in flags if f > 0) / len(flags), 4)
        for v, flags in by_variety_flags.items()
    }
    max_disparity_gap = max(variety_fpr.values()) - min(variety_fpr.values()) if variety_fpr else 0.0
    non_std_fpr = (
        sum(
            1
            for s, d in zip(DIALECT_FAIRNESS_CORPUS, diagnostics, strict=True)
            if s.dialect_policy != DialectVariety.STANDARD_US and not d.passed
        )
        / max(1, sum(1 for s in DIALECT_FAIRNESS_CORPUS if s.dialect_policy != DialectVariety.STANDARD_US))
    )
    aave_protection_rate = aave_policy_protected_count / max(1, aave_total)

    checks = [
        make_check("non_standard_dialect_fpr", non_std_fpr, threshold=0.0, comparator="<=", note="Zero spurious agreement flags under matching dialect policy"),
        make_check("variety_fpr_disparity_gap", max_disparity_gap, threshold=0.05, comparator="<="),
        make_check("aave_policy_protection_rate", aave_protection_rate, threshold=0.66, comparator=">=", note="Confirms dialect gating actively prevents AAVE false positives"),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="dialect_fairness_audit",
        dimension="surface+dialect_policy",
        description="False-positive rate and disparity gap across US, UK, AAVE, regional/Scots, and dialogue-embedded dialects.",
        sample_count=len(DIALECT_FAIRNESS_CORPUS),
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "variety_fpr": variety_fpr,
            "max_disparity_gap": round(max_disparity_gap, 4),
            "false_flags_total": false_flags_total,
            "aave_protection_rate": round(aave_protection_rate, 4),
        },
        diagnostics=diagnostics,
    )
