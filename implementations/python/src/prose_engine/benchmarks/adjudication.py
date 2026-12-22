"""Benchmark 7: Goal-conditioned adjudication & voice-protection fidelity.

Validates that:
  1. Identical linguistic patterns receive appropriately differentiated
     EvidenceClass and contextual framing across Academic History, Fast YA
     Fantasy, and Literary Fiction goals.
  2. Protecting a stylistic feature or repeatedly marking it intentional
     flips adjudication toward INTENTIONAL / lowers priority WITHOUT dulling
     sensitivity to unrelated HIGH_CONSTRAINT surface errors.
"""

from __future__ import annotations

import time

from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.engine import ProseEngine
from prose_engine.models.document import DocumentMetadata
from prose_engine.models.evidence import EvidenceClass, IntentionalityVerdict
from prose_engine.models.goals import GoalPresets, TextFunction
from prose_engine.models.profile import FeedbackAction

_SHARED_PASSAGE = (
    "The rapid institutionalization of imperial taxation policies and the administrative "
    "consolidation of provincial borderland jurisdictions transformed coastal governance. "
    "The systemic centralization of judicial authorization created unprecedented bureaucratic friction.\n\n"
    "Silence. Cold iron. Rain on the courtyard flagstones. No mercy. Not tonight. Not ever again.\n\n"
    "The lantern swung across the cold lantern light. The cold shadow crossed the lantern shadow."
)


def run_adjudication_benchmark(spacy_model: str = "en_core_web_sm") -> BenchmarkResult:
    t0 = time.perf_counter()
    engine = ProseEngine(spacy_model=spacy_model)
    diagnostics: list[CaseDiagnostic] = []

    # ------------------------------------------------------------------
    # Check 1: Goal-conditioned framing differentiation across 3 goals
    # ------------------------------------------------------------------
    rep_acad = engine.analyze_stateless(_SHARED_PASSAGE, goal_profile=GoalPresets.academic_history())
    rep_ya = engine.analyze_stateless(
        _SHARED_PASSAGE,
        goal_profile=GoalPresets.ya_fantasy(),
        metadata=DocumentMetadata(text_function=TextFunction.ACTION),
    )
    rep_lit = engine.analyze_stateless(_SHARED_PASSAGE, goal_profile=GoalPresets.literary_fiction())

    acad_map = {o.pattern_key: o for o in rep_acad.observations}
    ya_map = {o.pattern_key: o for o in rep_ya.observations}
    lit_map = {o.pattern_key: o for o in rep_lit.observations}

    frag_diff_ok = (
        "syntax.fragments" in acad_map
        and "syntax.fragments" in ya_map
        and "syntax.fragments" in lit_map
        and acad_map["syntax.fragments"].evidence_class == EvidenceClass.GOAL_CONDITIONED_CONVENTION
        and lit_map["syntax.fragments"].evidence_class == EvidenceClass.VOICE_BEARING_AESTHETIC
        and len({
            acad_map["syntax.fragments"].summary,
            ya_map["syntax.fragments"].summary,
            lit_map["syntax.fragments"].summary,
        }) == 3
    )
    diagnostics.append(
        CaseDiagnostic(
            case_id="goal_conditioned_fragments",
            passed=frag_diff_ok,
            expected={"distinct_summaries": 3, "academic_class": "goal_conditioned_convention", "literary_class": "voice_bearing_aesthetic"},
            observed={
                "academic_class": acad_map["syntax.fragments"].evidence_class.value if "syntax.fragments" in acad_map else None,
                "literary_class": lit_map["syntax.fragments"].evidence_class.value if "syntax.fragments" in lit_map else None,
            },
        )
    )

    np_diff_ok = (
        "syntax.dense_noun_phrases" in acad_map
        and "syntax.dense_noun_phrases" in ya_map
        and "academic registers" in acad_map["syntax.dense_noun_phrases"].summary.lower()
        and "slowing pace" in ya_map["syntax.dense_noun_phrases"].summary.lower()
    )
    diagnostics.append(
        CaseDiagnostic(
            case_id="goal_conditioned_dense_np",
            passed=np_diff_ok,
            expected={"academic_framed_as_register": True, "ya_framed_as_pace_tradeoff": True},
            observed={
                "acad_present": "syntax.dense_noun_phrases" in acad_map,
                "ya_present": "syntax.dense_noun_phrases" in ya_map,
            },
        )
    )

    # ------------------------------------------------------------------
    # Check 2: Voice protection + feedback preserves high-constraint errors
    # ------------------------------------------------------------------
    engine.create_writer("adj_writer", goal_profile=GoalPresets.ya_fantasy())
    meta = DocumentMetadata(text_function=TextFunction.ACTION)
    text_with_frags_and_typo = (
        "Ash. Smoke. Steel. She leaped over the the broken cart. Gone. Nothing left. Only silence."
    )

    before = engine.analyze("adj_writer", text_with_frags_and_typo, metadata=meta)
    before_frag = next((o for o in before.observations if o.pattern_key == "syntax.fragments"), None)
    before_dup = next((o for o in before.observations if o.pattern_key == "surface.duplicate_token"), None)

    engine.record_feedback(
        "adj_writer",
        pattern_key="syntax.fragments",
        action=FeedbackAction.MARK_INTENTIONAL,
        context_function="action",
    )
    engine.protect_feature(
        "adj_writer",
        feature_key="syntax.fragments",
        reason="Deliberate staccato action voice.",
        scope="action",
    )

    after = engine.analyze("adj_writer", text_with_frags_and_typo, metadata=meta)
    after_frag = next((o for o in after.observations if o.pattern_key == "syntax.fragments"), None)
    after_dup = next((o for o in after.observations if o.pattern_key == "surface.duplicate_token"), None)

    protection_ok = (
        before_frag is not None
        and after_frag is not None
        and after_frag.protected_by_writer is True
        and after_frag.intentionality == IntentionalityVerdict.INTENTIONAL
        and after_frag.priority_score <= before_frag.priority_score
    )
    high_constraint_preserved = (
        before_dup is not None
        and after_dup is not None
        and after_dup.evidence_class == EvidenceClass.HIGH_CONSTRAINT
        and after_dup.intentionality == IntentionalityVerdict.LIKELY_UNINTENDED
        and after_dup.priority_score >= 0.85
    )

    diagnostics.append(
        CaseDiagnostic(
            case_id="voice_protection_specificity",
            passed=protection_ok and high_constraint_preserved,
            expected={"fragments_protected": True, "duplicate_typo_still_high_constraint": True},
            observed={
                "protection_ok": protection_ok,
                "high_constraint_preserved": high_constraint_preserved,
            },
        )
    )

    # ------------------------------------------------------------------
    # Check 3: Non-generative guarantee & measurement boundaries present
    # ------------------------------------------------------------------
    boundaries_ok = (
        len(rep_acad.boundaries.can_measure) >= 3
        and len(rep_acad.boundaries.cannot_determine) >= 3
    )
    diagnostics.append(
        CaseDiagnostic(
            case_id="explicit_measurement_boundaries",
            passed=boundaries_ok,
            expected={"boundaries_declared": True},
            observed={
                "can_measure": len(rep_acad.boundaries.can_measure),
                "cannot_determine": len(rep_acad.boundaries.cannot_determine),
            },
        )
    )

    score = sum(
        [
            int(frag_diff_ok),
            int(np_diff_ok),
            int(protection_ok),
            int(high_constraint_preserved),
            int(boundaries_ok),
        ]
    ) / 5.0

    checks = [
        make_check("adjudication_pass_rate", score, threshold=1.0, comparator=">="),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="goal_adjudication_and_protection",
        dimension="adjudication+controls",
        description="Goal-conditioned framing differentiation, voice protection specificity, and high-constraint preservation.",
        sample_count=5,
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "frag_diff_ok": frag_diff_ok,
            "np_diff_ok": np_diff_ok,
            "protection_ok": protection_ok,
            "high_constraint_preserved": high_constraint_preserved,
            "boundaries_ok": boundaries_ok,
        },
        diagnostics=diagnostics,
    )
