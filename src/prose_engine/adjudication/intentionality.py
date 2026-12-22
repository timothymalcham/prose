"""Intentionality adjudication & evidence synthesis.

Assembles multiple lines of evidence before labeling any observed pattern as
likely unintended, intentional, or uncertain—and explicitly abstains when
evidence conflicts or crosses into subjective aesthetics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from prose_engine.models.document import DocumentMetadata
from prose_engine.models.evidence import EvidenceClass, EvidenceSignal, IntentionalityVerdict
from prose_engine.models.goals import Conspicuousness, TextFunction, WriterGoalProfile
from prose_engine.models.profile import FeedbackAction, WriterProfile


@dataclass
class AdjudicationInput:
    pattern_key: str
    dimension: str
    base_evidence_class: EvidenceClass
    mechanical_error_prob: float = 0.0
    dialect_sensitive: bool = False
    in_dialogue: bool = False
    corpus_recurrence_rate: float = 0.0  # fraction of past docs displaying this pattern
    rhetorical_clustering_score: float = 0.0  # 0..1 concentration in rhetorically meaningful spots
    self_baseline_z: float | None = None
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)


@dataclass
class AdjudicationOutcome:
    evidence_class: EvidenceClass
    verdict: IntentionalityVerdict
    confidence: float
    abstained: bool
    abstention_reason: str | None
    protected_by_writer: bool
    priority_score: float
    signals: list[EvidenceSignal]


class IntentionalityAdjudicator:
    """Combines linguistic, contextual, baseline, and writer-preference evidence."""

    def adjudicate(
        self,
        item: AdjudicationInput,
        goal: WriterGoalProfile,
        profile: WriterProfile | None = None,
    ) -> AdjudicationOutcome:
        signals: list[EvidenceSignal] = []
        ctx = item.metadata.text_function.value

        # 1. Explicit writer protection overrides normalization immediately
        is_protected = False
        if profile is not None:
            is_protected = (
                profile.is_feature_protected(item.pattern_key, ctx)
                or profile.is_feature_protected(item.pattern_key, "dialogue" if item.in_dialogue else "narration")
            )
        else:
            for pf in goal.protected_features:
                if pf.feature_key == item.pattern_key and pf.scope in {"global", ctx}:
                    is_protected = True
                    break

        if is_protected:
            signals.append(
                EvidenceSignal(
                    factor="writer_protected_feature",
                    direction="supports_intentional",
                    weight=1.0,
                    detail=f"Writer explicitly protected '{item.pattern_key}' from normalization.",
                )
            )
            return AdjudicationOutcome(
                evidence_class=EvidenceClass.VOICE_BEARING_AESTHETIC,
                verdict=IntentionalityVerdict.INTENTIONAL,
                confidence=0.95,
                abstained=False,
                abstention_reason=None,
                protected_by_writer=True,
                priority_score=0.2,
                signals=signals,
            )

        # 2. Dialect policy check
        if item.dialect_sensitive and not goal.is_standard_edited_english():
            signals.append(
                EvidenceSignal(
                    factor="dialect_policy",
                    direction="supports_intentional",
                    weight=0.9,
                    detail=(
                        f"Selected dialect '{goal.dialect.value}' differs from standardized edited English; "
                        f"abstaining from mechanical error judgment."
                    ),
                )
            )
            return AdjudicationOutcome(
                evidence_class=EvidenceClass.WEAK_OR_CONTESTED,
                verdict=IntentionalityVerdict.UNCERTAIN,
                confidence=0.35,
                abstained=True,
                abstention_reason="Abstained under non-standard dialect policy to avoid mislabeling community grammar.",
                protected_by_writer=False,
                priority_score=0.15,
                signals=signals,
            )

        unintended_score = 0.0
        intentional_score = 0.0

        # 3. Mechanical error prior
        if item.mechanical_error_prob > 0:
            unintended_score += item.mechanical_error_prob * 1.2
            signals.append(
                EvidenceSignal(
                    factor="mechanical_prior",
                    direction="supports_unintended",
                    weight=round(item.mechanical_error_prob, 2),
                    detail=f"Pattern carries a {item.mechanical_error_prob:.0%} mechanical/unintended prior.",
                )
            )

        # 4. Corpus recurrence (stable personal habit -> supports intentionality)
        if item.corpus_recurrence_rate >= 0.45:
            w = min(0.85, item.corpus_recurrence_rate)
            intentional_score += w
            signals.append(
                EvidenceSignal(
                    factor="corpus_recurrence",
                    direction="supports_intentional",
                    weight=round(w, 2),
                    detail=f"Recurs across {item.corpus_recurrence_rate * 100:.0f}% of the writer's prior texts.",
                )
            )

        # 5. Rhetorical/contextual concentration
        if item.rhetorical_clustering_score >= 0.5:
            w = round(item.rhetorical_clustering_score * 0.85, 2)
            intentional_score += w
            signals.append(
                EvidenceSignal(
                    factor="rhetorical_clustering",
                    direction="supports_intentional",
                    weight=w,
                    detail="Pattern concentrates in rhetorically salient contexts (e.g., action, shock, or motifs).",
                )
            )

        # 6. Dialogue isolation
        if item.in_dialogue:
            intentional_score += 0.45
            signals.append(
                EvidenceSignal(
                    factor="dialogue_context",
                    direction="supports_intentional",
                    weight=0.45,
                    detail="Occurs within character dialogue where non-standard or fragmented syntax often reflects speech.",
                )
            )

        # 7. Goal conspicuousness & scene function
        if item.base_evidence_class == EvidenceClass.VOICE_BEARING_AESTHETIC:
            if goal.conspicuousness == Conspicuousness.FOREGROUNDED:
                intentional_score += 0.55
                signals.append(
                    EvidenceSignal(
                        factor="goal_conspicuousness",
                        direction="supports_intentional",
                        weight=0.55,
                        detail="Writer's goal explicitly favors foregrounded, stylistically conspicuous prose.",
                    )
                )
            elif item.metadata.text_function in {TextFunction.ACTION, TextFunction.INTERIOR_MONOLOGUE}:
                intentional_score += 0.4
                signals.append(
                    EvidenceSignal(
                        factor="scene_function",
                        direction="supports_intentional",
                        weight=0.4,
                        detail=f"Scene function '{ctx}' commonly employs this stylistic cadence.",
                    )
                )

        # 8. Self-baseline departure
        if item.self_baseline_z is not None and abs(item.self_baseline_z) >= 2.0:
            if item.base_evidence_class in {
                EvidenceClass.HIGH_CONSTRAINT,
                EvidenceClass.STRONG_EMPIRICAL_TENDENCY,
            }:
                unintended_score += 0.35
                signals.append(
                    EvidenceSignal(
                        factor="baseline_departure",
                        direction="supports_unintended",
                        weight=0.35,
                        detail=f"Departs sharply from your usual baseline (robust z={item.self_baseline_z:+.2f}).",
                    )
                )
            else:
                signals.append(
                    EvidenceSignal(
                        factor="baseline_departure",
                        direction="neutral",
                        weight=0.35,
                        detail=f"Unusual relative to your own corpus (robust z={item.self_baseline_z:+.2f}); could be deliberate modulation.",
                    )
                )

        # 9. Historical writer feedback (preference & interpretation data)
        priority_adj = 0.0
        if profile is not None:
            relevant = [fb for fb in profile.feedback_history if fb.pattern_key == item.pattern_key]
            ctx_intentional = sum(
                1
                for fb in relevant
                if fb.action == FeedbackAction.MARK_INTENTIONAL
                and (fb.context_function == ctx or fb.context_function == "general")
            )
            dismissed = sum(1 for fb in relevant if fb.action == FeedbackAction.DISMISS)
            accepted = sum(1 for fb in relevant if fb.action == FeedbackAction.ACCEPT)

            if ctx_intentional > 0:
                w = min(0.95, 0.35 * ctx_intentional)
                intentional_score += w
                priority_adj -= 0.15 * min(3, ctx_intentional)
                signals.append(
                    EvidenceSignal(
                        factor="writer_feedback_intentional",
                        direction="supports_intentional",
                        weight=round(w, 2),
                        detail=f"Previously marked intentional {ctx_intentional} time(s) in similar contexts.",
                    )
                )
            if dismissed > 0:
                intentional_score += min(0.45, 0.15 * dismissed)
                priority_adj -= 0.08 * min(3, dismissed)
            if accepted > 0:
                unintended_score += min(0.6, 0.2 * accepted)
                priority_adj += 0.12 * min(3, accepted)
                signals.append(
                    EvidenceSignal(
                        factor="writer_feedback_accepted",
                        direction="supports_unintended",
                        weight=round(min(0.6, 0.2 * accepted), 2),
                        detail=f"Writer previously accepted {accepted} warning(s) for this pattern.",
                    )
                )

            priority_adj += profile.pattern_priority_adjustments.get(item.pattern_key, 0.0)

        # Combine evidence into verdict, confidence, and possible abstention
        margin = unintended_score - intentional_score
        total_ev = unintended_score + intentional_score

        if item.base_evidence_class == EvidenceClass.WEAK_OR_CONTESTED:
            verdict = IntentionalityVerdict.UNCERTAIN
            abstained = True
            abstention_reason = "Observation lies in contested aesthetic territory where reader preferences diverge."
            confidence = 0.3
        elif abs(margin) < 0.28 and total_ev >= 0.45:
            verdict = IntentionalityVerdict.UNCERTAIN
            abstained = True
            abstention_reason = (
                "Conflicting signals between processing/mechanical evidence and stylistic/contextual cues."
            )
            confidence = 0.42
        elif margin >= 0.28:
            verdict = IntentionalityVerdict.LIKELY_UNINTENDED
            abstained = False
            abstention_reason = None
            confidence = min(0.95, 0.52 + 0.28 * margin)
        elif margin <= -0.28:
            verdict = IntentionalityVerdict.INTENTIONAL
            abstained = False
            abstention_reason = None
            confidence = min(0.92, 0.52 + 0.28 * abs(margin))
        else:
            verdict = IntentionalityVerdict.UNCERTAIN
            abstained = False
            abstention_reason = None
            confidence = 0.5

        base_priority = {
            EvidenceClass.HIGH_CONSTRAINT: 0.90,
            EvidenceClass.STRONG_EMPIRICAL_TENDENCY: 0.72,
            EvidenceClass.GOAL_CONDITIONED_CONVENTION: 0.55,
            EvidenceClass.VOICE_BEARING_AESTHETIC: 0.40,
            EvidenceClass.WEAK_OR_CONTESTED: 0.20,
        }[item.base_evidence_class]

        if verdict == IntentionalityVerdict.INTENTIONAL:
            base_priority *= 0.6
        priority = float(max(0.05, min(1.0, base_priority + priority_adj)))

        return AdjudicationOutcome(
            evidence_class=item.base_evidence_class,
            verdict=verdict,
            confidence=round(confidence, 3),
            abstained=abstained,
            abstention_reason=abstention_reason,
            protected_by_writer=False,
            priority_score=round(priority, 3),
            signals=signals,
        )
