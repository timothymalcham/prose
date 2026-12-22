"""Deterministic, author-written, goal-conditioned feedback template engine.

Strictly non-generative: never rewrites prose, never invents text, and never
reduces prose to a single numeric quality score. Every observation preserves
measured features, concrete examples, baseline context, uncertainty, and
stylistic tradeoffs conditioned on the writer's declared goals.
"""

from __future__ import annotations

import uuid

from prose_engine.adjudication.intentionality import AdjudicationInput, IntentionalityAdjudicator
from prose_engine.models.document import DocumentMetadata
from prose_engine.models.evidence import EvidenceClass, IntentionalityVerdict, Observation
from prose_engine.models.goals import (
    CommunicativePurpose,
    Conspicuousness,
    Genre,
    PacePreference,
    TextFunction,
    WriterGoalProfile,
)
from prose_engine.models.metrics import HierarchicalAnalysis
from prose_engine.models.profile import WriterProfile
from prose_engine.models.report import BaselineComparison, SelfBaselineDelta


def _is_academic(goal: WriterGoalProfile) -> bool:
    return goal.genre in {Genre.ACADEMIC_HISTORY, Genre.ACADEMIC_GENERAL, Genre.TECHNICAL_NONFICTION} or (
        goal.purpose in {CommunicativePurpose.HISTORICAL_ANALYSIS, CommunicativePurpose.INFORM_EXPLAIN}
    )


def _is_literary_foregrounded(goal: WriterGoalProfile) -> bool:
    return goal.genre == Genre.LITERARY_FICTION or goal.conspicuousness == Conspicuousness.FOREGROUNDED


def _is_fast_narrative(goal: WriterGoalProfile, metadata: DocumentMetadata) -> bool:
    return (
        goal.pace == PacePreference.FAST
        or metadata.text_function == TextFunction.ACTION
        or goal.genre in {Genre.YA_FANTASY, Genre.THRILLER_MYSTERY, Genre.MIDDLE_GRADE}
    )


def _delta_map(baselines: BaselineComparison) -> dict[str, SelfBaselineDelta]:
    return {d.feature_key: d for d in baselines.self_deltas}


def _corpus_recurrence(profile: WriterProfile | None, feature_key: str, threshold: float) -> float:
    if profile is None or not profile.documents:
        return 0.0
    hits = sum(1 for d in profile.documents if d.feature_vector.get(feature_key, 0.0) >= threshold)
    return hits / len(profile.documents)


def _threshold_scale(profile: WriterProfile | None, pattern_key: str) -> float:
    """Learned sensitivity multiplier (>1.0 means writer marked this intentional before)."""
    if profile is None:
        return 1.0
    return max(0.5, min(3.0, 1.0 + profile.pattern_threshold_adjustments.get(pattern_key, 0.0)))


def render_observations(
    hierarchy: HierarchicalAnalysis,
    baselines: BaselineComparison,
    goal: WriterGoalProfile,
    metadata: DocumentMetadata,
    profile: WriterProfile | None = None,
) -> list[Observation]:
    """Generate evidenced, goal-conditioned observations from all measured dimensions."""
    adjudicator = IntentionalityAdjudicator()
    snap = hierarchy.document
    deltas = _delta_map(baselines)
    observations: list[Observation] = []

    academic = _is_academic(goal)
    literary = _is_literary_foregrounded(goal)
    fast_narr = _is_fast_narrative(goal, metadata)

    # ------------------------------------------------------------------
    # 1. Surface correctness (HIGH_CONSTRAINT)
    # ------------------------------------------------------------------
    if snap.surface.issues:
        by_kind: dict[str, list] = {}
        for issue in snap.surface.issues:
            by_kind.setdefault(issue.kind, []).append(issue)

        kind_titles = {
            "duplicate_token": "Repeated adjacent word",
            "malformed_punctuation": "Malformed or unmatched punctuation",
            "naming_inconsistency": "Possible internal naming inconsistency",
            "agreement_mismatch": "Subject-verb agreement check",
        }
        for kind, items in by_kind.items():
            pattern_key = f"surface.{kind}"
            dialect_sensitive = any(i.dialect_sensitive for i in items)
            avg_conf = sum(i.confidence for i in items) / len(items)
            outcome = adjudicator.adjudicate(
                AdjudicationInput(
                    pattern_key=pattern_key,
                    dimension="surface",
                    base_evidence_class=EvidenceClass.HIGH_CONSTRAINT,
                    mechanical_error_prob=avg_conf,
                    dialect_sensitive=dialect_sensitive,
                    metadata=metadata,
                ),
                goal=goal,
                profile=profile,
            )
            examples = "; ".join(i.detail for i in items[:3])
            if outcome.abstained:
                summary = (
                    f"Detected {len(items)} instance(s) of {kind_titles.get(kind, kind).lower()} "
                    f"under standardized edited English rules, but abstained because your dialect "
                    f"setting is '{goal.dialect.value}'."
                )
            else:
                summary = (
                    f"Detected {len(items)} probable unintended mechanical issue(s): {examples}"
                )
            observations.append(
                Observation(
                    id=f"obs_{uuid.uuid4().hex[:10]}",
                    dimension="surface",
                    pattern_key=pattern_key,
                    evidence_class=outcome.evidence_class,
                    intentionality=outcome.verdict,
                    confidence=outcome.confidence,
                    title=kind_titles.get(kind, kind),
                    summary=summary,
                    tradeoffs=["High-constraint mechanics rarely carry stylistic value unless intentional in dialect or experimental speech."],
                    evidence_signals=outcome.signals,
                    measured_values={"count": len(items)},
                    spans=[i.span for i in items[:5]],
                    abstained=outcome.abstained,
                    abstention_reason=outcome.abstention_reason,
                    protected_by_writer=outcome.protected_by_writer,
                    priority_score=outcome.priority_score,
                )
            )

    # ------------------------------------------------------------------
    # 2. Ambiguous pronoun antecedents (STRONG_EMPIRICAL_TENDENCY)
    # ------------------------------------------------------------------
    ambig_count = snap.cohesion.ambiguous_pronoun_count
    if ambig_count >= 1:
        pattern_key = "cohesion.ambiguous_pronoun"
        d_amb = deltas.get("cohesion.ambiguous_pronoun_rate")
        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="cohesion",
                base_evidence_class=EvidenceClass.STRONG_EMPIRICAL_TENDENCY,
                mechanical_error_prob=0.68 if goal.ambiguity_tolerance < 0.6 else 0.35,
                self_baseline_z=d_amb.robust_z if d_amb else None,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )
        sample_details = "; ".join(
            f"'{inst.pronoun}' with candidates {', '.join(inst.candidate_antecedents)}"
            for inst in snap.cohesion.ambiguous_pronouns[:3]
        )
        summary = (
            f"{ambig_count} sentence(s) contain a third-person pronoun with multiple grammatically "
            f"compatible antecedents in the preceding window ({sample_details}). "
            f"This pattern is associated with reader regressions and unintended referential ambiguity."
        )
        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="cohesion",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=outcome.verdict,
                confidence=outcome.confidence,
                title="Competing pronoun antecedents",
                summary=summary,
                tradeoffs=[
                    "Clarifying the referent lowers processing load, though close POV or deliberate narrative mystery can sometimes tolerate temporary ambiguity."
                ],
                evidence_signals=outcome.signals,
                measured_values={
                    "ambiguous_pronoun_count": ambig_count,
                    "rate_per_100_sentences": snap.cohesion.ambiguous_pronoun_rate_per_100_sents,
                },
                baseline_context={"self_delta": d_amb.model_dump() if d_amb else None},
                spans=[i.span for i in snap.cohesion.ambiguous_pronouns[:5]],
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 3. Dense noun phrases & nominalizations (GOAL_CONDITIONED_CONVENTION)
    # ------------------------------------------------------------------
    cnp_ratio = snap.syntax.complex_noun_phrase_ratio
    nom_rate = snap.register_profile.nominalization_per_100_words
    cnp_thresh = (0.24 if academic else 0.16) * _threshold_scale(profile, "syntax.dense_noun_phrases")
    if cnp_ratio >= cnp_thresh or (nom_rate >= (7.5 if academic else 3.8) * _threshold_scale(profile, "syntax.dense_noun_phrases")):
        pattern_key = "syntax.dense_noun_phrases"
        d_cnp = deltas.get("syntax.complex_np_ratio")
        recur = _corpus_recurrence(profile, "syntax.complex_np_ratio", 0.18)
        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="syntax",
                base_evidence_class=EvidenceClass.GOAL_CONDITIONED_CONVENTION,
                mechanical_error_prob=0.15,
                corpus_recurrence_rate=recur,
                self_baseline_z=d_cnp.robust_z if d_cnp else None,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )

        if academic:
            summary = (
                f"This passage is highly informationally dense ({cnp_ratio * 100:.0f}% complex noun phrases; "
                f"{nom_rate:.1f} nominalizations per 100 words). That is consistent with academic registers, "
                f"but densely stacked modifiers can make attachment harder for readers to track."
            )
            tradeoff = "Nominal compression packs scholarly precision into fewer sentences at the cost of higher working-memory demand."
        elif literary:
            unusual_note = (
                f"unusual relative to your typical corpus median ({d_cnp.writer_median * 100:.0f}%)"
                if d_cnp and d_cnp.robust_z >= 1.25
                else "present across this passage"
            )
            summary = (
                f"Elevated noun-phrase density ({cnp_ratio * 100:.0f}% complex NPs; {nom_rate:.1f} nominalizations/100 words) "
                f"is {unusual_note}. In reflective or descriptive moments, this architectural density may be serving deliberate emphasis."
            )
            tradeoff = "Layered nominal texture slows reading pace and deepens reflective tone."
        else:
            summary = (
                f"This passage carries dense noun phrases ({cnp_ratio * 100:.0f}%) and nominalizations "
                f"({nom_rate:.1f}/100 words), shifting away from verbal, action-oriented syntax and potentially "
                f"slowing pace relative to your {goal.label} goal."
            )
            tradeoff = "Replacing abstract nominal stacks with finite verbs generally accelerates narrative momentum."

        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="syntax",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=outcome.verdict,
                confidence=outcome.confidence,
                title="Dense noun phrases & nominalization load",
                summary=summary,
                tradeoffs=[tradeoff],
                evidence_signals=outcome.signals,
                measured_values={
                    "complex_np_ratio": cnp_ratio,
                    "nominalization_per_100_words": nom_rate,
                    "informational_vs_involved": snap.register_profile.informational_vs_involved,
                },
                baseline_context={"self_delta": d_cnp.model_dump() if d_cnp else None},
                spans=snap.syntax.complex_np_spans[:5],
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 4. Heavily embedded long sentences (STRONG_EMPIRICAL_TENDENCY)
    # ------------------------------------------------------------------
    heavy_spans = snap.syntax.heavy_embedding_spans
    if len(heavy_spans) >= 2 or snap.syntax.mean_dependency_distance >= (4.3 if academic else 3.4):
        pattern_key = "syntax.heavy_embedding"
        d_mdd = deltas.get("syntax.mean_dependency_distance")
        recur = _corpus_recurrence(profile, "syntax.embedded_heavy_ratio", 0.15)
        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="syntax",
                base_evidence_class=EvidenceClass.STRONG_EMPIRICAL_TENDENCY,
                mechanical_error_prob=0.25 if not literary else 0.1,
                corpus_recurrence_rate=recur,
                self_baseline_z=d_mdd.robust_z if d_mdd else None,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )
        baseline_note = ""
        if d_mdd and abs(d_mdd.robust_z) >= 1.25:
            direction = "higher" if d_mdd.robust_z > 0 else "lower"
            baseline_note = (
                f" This dependency distance ({snap.syntax.mean_dependency_distance:.2f}) is {direction} "
                f"than your personal median ({d_mdd.writer_median:.2f} in {d_mdd.context_scope})."
            )
        summary = (
            f"{len(heavy_spans)} sentence(s) exceed 32 words with at least two embedded subordinate clauses "
            f"(mean dependency distance {snap.syntax.mean_dependency_distance:.2f}, max {snap.syntax.max_dependency_distance:.0f})."
            f"{baseline_note} Deep local embedding increases working-memory load; verify whether it matches "
            f"the pacing and reader expectations of this section."
        )
        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="syntax",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=outcome.verdict,
                confidence=outcome.confidence,
                title="Long sentences with layered clause embedding",
                summary=summary,
                tradeoffs=[
                    "Periodic, multi-clause sentences can build cumulative rhythm or nuance, but may tax fast-reading or younger audiences."
                ],
                evidence_signals=outcome.signals,
                measured_values={
                    "heavy_embedded_sentences": len(heavy_spans),
                    "mean_dependency_distance": snap.syntax.mean_dependency_distance,
                    "embedded_heavy_ratio": snap.syntax.embedded_heavy_sentence_ratio,
                },
                baseline_context={"self_delta": d_mdd.model_dump() if d_mdd else None},
                spans=heavy_spans[:5],
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 5. Sentence fragments (VOICE_BEARING_AESTHETIC / GOAL_CONDITIONED)
    # ------------------------------------------------------------------
    frag_count = snap.syntax.fragment_count
    frag_ratio = snap.syntax.fragment_ratio
    frag_thresh = (0.04 if academic else 0.12) * _threshold_scale(profile, "syntax.fragments")
    if frag_count >= 2 and frag_ratio >= frag_thresh:
        pattern_key = "syntax.fragments"
        d_frag = deltas.get("syntax.fragment_ratio")
        recur = _corpus_recurrence(profile, "syntax.fragment_ratio", 0.08)
        rhetorical_cluster = 0.0
        if metadata.text_function in {TextFunction.ACTION, TextFunction.INTERIOR_MONOLOGUE}:
            rhetorical_cluster = 0.8
        elif snap.rhythm.short_sentence_ratio >= 0.35:
            rhetorical_cluster = 0.65

        base_cls = (
            EvidenceClass.GOAL_CONDITIONED_CONVENTION
            if academic
            else EvidenceClass.VOICE_BEARING_AESTHETIC
        )
        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="syntax",
                base_evidence_class=base_cls,
                mechanical_error_prob=0.45 if academic else 0.12,
                corpus_recurrence_rate=recur,
                rhetorical_clustering_score=rhetorical_cluster,
                self_baseline_z=d_frag.robust_z if d_frag else None,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )

        if academic:
            summary = (
                f"{frag_count} sentence fragment(s) ({frag_ratio * 100:.0f}% of sentences) occur in a section "
                f"otherwise targeting formal expository prose; verify that each is deliberate rather than a drafting artifact."
            )
            tradeoff = "Fragments stand out sharply in academic prose—effective only when clearly rhetorical."
        elif literary:
            recur_note = (
                f"recurs across {recur * 100:.0f}% of your drafts and behaves as a distinctive voice marker"
                if recur >= 0.4
                else "creates abrupt syntactic foregrounding here"
            )
            summary = (
                f"{frag_count} fragment(s) ({frag_ratio * 100:.0f}% of sentences) appear in this passage. "
                f"Fragmentation {recur_note} and should not be normalized automatically."
            )
            tradeoff = "Fragments heighten immediacy, shock, or interiority while interrupting smooth syntactic flow."
        else:
            if metadata.text_function == TextFunction.ACTION or snap.rhythm.short_sentence_ratio >= 0.3:
                summary = (
                    f"{frag_count} fragment(s) ({frag_ratio * 100:.0f}% of sentences) coincide with your shorter "
                    f"sentence-length band ({snap.rhythm.short_sentence_ratio * 100:.0f}% short sentences); "
                    f"this pattern supports a faster, punchier cadence."
                )
            else:
                summary = (
                    f"{frag_count} sentence fragment(s) ({frag_ratio * 100:.0f}% of sentences) occur here. "
                    f"Verify whether they are serving voice and rhythm or left over from drafting."
                )
            tradeoff = "Intentional fragments accelerate pace and voice closeness; excessive accidental ones can feel choppy."

        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="syntax",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=outcome.verdict,
                confidence=outcome.confidence,
                title="Sentence fragments & syntactic compression",
                summary=summary,
                tradeoffs=[tradeoff],
                evidence_signals=outcome.signals,
                measured_values={"fragment_count": frag_count, "fragment_ratio": frag_ratio},
                baseline_context={"self_delta": d_frag.model_dump() if d_frag else None},
                spans=snap.syntax.fragment_spans[:5],
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 6. Local lexical repetition vs recurring motif
    # ------------------------------------------------------------------
    rep_rate = snap.lexical.local_lemma_repetition_rate
    motifs = snap.foregrounding.recurring_motifs
    rep_thresh = 0.065 * _threshold_scale(profile, "lexical.repetition")
    if rep_rate >= rep_thresh and snap.lexical.top_repeated_lemmas:
        pattern_key = "lexical.repetition"
        d_rep = deltas.get("lexical.local_repetition_rate")
        motif_overlap = [w for w in snap.lexical.top_repeated_lemmas if w in motifs]
        rhetorical_cluster = 0.75 if (motif_overlap and not academic) else 0.15

        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="lexical",
                base_evidence_class=(
                    EvidenceClass.VOICE_BEARING_AESTHETIC if (literary and motif_overlap) else EvidenceClass.GOAL_CONDITIONED_CONVENTION
                ),
                mechanical_error_prob=0.35 if academic else 0.2,
                rhetorical_clustering_score=rhetorical_cluster,
                self_baseline_z=d_rep.robust_z if d_rep else None,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )
        top_terms = ", ".join(f"'{k}' ({v}x)" for k, v in list(snap.lexical.top_repeated_lemmas.items())[:4])

        if academic:
            summary = (
                f"Elevated local repetition ({rep_rate * 100:.1f}% of content words repeated in tight windows; "
                f"frequent terms: {top_terms}). Technical terms legitimately repeat for precision, but "
                f"non-technical framing words repeating close together may indicate accidental redundancy."
            )
            tradeoff = "Repeating precise domain terms aids clarity; repeating non-technical framing phrasing can feel static."
        elif literary and motif_overlap:
            summary = (
                f"Recurring imagery ({', '.join(motif_overlap[:4])}) reappears across multiple paragraphs "
                f"(frequent terms: {top_terms}). Because it spans distinct sections, it behaves more like a "
                f"thematic motif than accidental redundancy."
            )
            tradeoff = "Motif recurrence deepens cohesion and resonance, whereas unintended proximity echoes can distract."
        else:
            summary = (
                f"Repeated content lemmas appear in tight windows ({rep_rate * 100:.1f}%; top terms: {top_terms}). "
                f"Check whether this repetition reinforces emphasis or makes exposition feel static relative "
                f"to your {goal.pace.value} pace goal."
            )
            tradeoff = "Deliberate repetition creates cadence or motif; accidental echoes flatten lexical texture."

        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="lexical",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=outcome.verdict,
                confidence=outcome.confidence,
                title="Lexical repetition & recurring motifs",
                summary=summary,
                tradeoffs=[tradeoff],
                evidence_signals=outcome.signals,
                measured_values={
                    "local_repetition_rate": rep_rate,
                    "top_repeated_lemmas": snap.lexical.top_repeated_lemmas,
                    "cross_paragraph_motifs": motifs,
                },
                baseline_context={"self_delta": d_rep.model_dump() if d_rep else None},
                spans=snap.lexical.repeated_lemma_spans[:5],
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 7. Discourse signposting (academic / argumentative)
    # ------------------------------------------------------------------
    if academic and snap.surface.paragraph_count >= 3 and snap.discourse.explicit_paragraph_transition_ratio < 0.25:
        pattern_key = "discourse.paragraph_signposting"
        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="discourse",
                base_evidence_class=EvidenceClass.GOAL_CONDITIONED_CONVENTION,
                mechanical_error_prob=0.1,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )
        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="discourse",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=outcome.verdict,
                confidence=outcome.confidence,
                title="Explicit paragraph signposting",
                summary=(
                    f"Only {snap.discourse.explicit_paragraph_transition_ratio * 100:.0f}% of paragraph openings "
                    f"use explicit discourse connectives across {snap.surface.paragraph_count} paragraphs "
                    f"(paragraph boundary lexical overlap: {snap.cohesion.paragraph_boundary_overlap:.2f}). "
                    f"In {goal.label}, readers often rely on explicit logical transitions between analytical steps."
                ),
                tradeoffs=[
                    "Explicit transitions clarify argumentative architecture, while implicit topic-chaining can feel cleaner when chronology is self-evident."
                ],
                evidence_signals=outcome.signals,
                measured_values={
                    "explicit_transition_ratio": snap.discourse.explicit_paragraph_transition_ratio,
                    "paragraph_boundary_overlap": snap.cohesion.paragraph_boundary_overlap,
                },
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 8. Stylistic foregrounding & rhythmic voice markers (VOICE_BEARING)
    # ------------------------------------------------------------------
    if (
        snap.foregrounding.foregrounding_density >= 0.25
        or snap.rhythm.parallelism_anaphora_count >= 2
    ):
        pattern_key = "foregrounding.stylistic_devices"
        recur = _corpus_recurrence(profile, "foregrounding.density", 0.2)
        outcome = adjudicator.adjudicate(
            AdjudicationInput(
                pattern_key=pattern_key,
                dimension="foregrounding",
                base_evidence_class=EvidenceClass.VOICE_BEARING_AESTHETIC,
                mechanical_error_prob=0.0,
                corpus_recurrence_rate=recur,
                rhetorical_clustering_score=0.7,
                metadata=metadata,
            ),
            goal=goal,
            profile=profile,
        )
        summary = (
            f"Notable stylistic foregrounding detected (density {snap.foregrounding.foregrounding_density:.2f}/sentence; "
            f"sentence-initial conjunctions {snap.foregrounding.sentence_initial_conjunction_ratio * 100:.0f}%, "
            f"parallelism/anaphora {snap.rhythm.parallelism_anaphora_count} instance(s)). "
            f"Foregrounded syntax slows readers slightly while increasing rhythmic and aesthetic salience."
        )
        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="foregrounding",
                pattern_key=pattern_key,
                evidence_class=outcome.evidence_class,
                intentionality=IntentionalityVerdict.INTENTIONAL if not outcome.abstained else outcome.verdict,
                confidence=outcome.confidence,
                title="Foregrounded rhetoric & rhythmic patterning",
                summary=summary,
                tradeoffs=[
                    "Foregrounding builds unmistakable voice and emotional emphasis; in transparent-prose contexts, overuse can draw attention away from content."
                ],
                evidence_signals=outcome.signals,
                measured_values={
                    "foregrounding_density": snap.foregrounding.foregrounding_density,
                    "parallelism_count": snap.rhythm.parallelism_anaphora_count,
                    "initial_conjunction_ratio": snap.foregrounding.sentence_initial_conjunction_ratio,
                },
                spans=(snap.foregrounding.notable_spans[:3] + snap.rhythm.parallel_spans[:2]),
                abstained=outcome.abstained,
                abstention_reason=outcome.abstention_reason,
                protected_by_writer=outcome.protected_by_writer,
                priority_score=outcome.priority_score,
            )
        )

    # ------------------------------------------------------------------
    # 9. Multivariate baseline departure (ML anomaly detection)
    # ------------------------------------------------------------------
    if baselines.is_baseline_outlier and baselines.outlier_contributing_features:
        pattern_key = "ml.baseline_departure"
        contributors = ", ".join(baselines.outlier_contributing_features[:4])
        observations.append(
            Observation(
                id=f"obs_{uuid.uuid4().hex[:10]}",
                dimension="voice",
                pattern_key=pattern_key,
                evidence_class=EvidenceClass.VOICE_BEARING_AESTHETIC,
                intentionality=IntentionalityVerdict.UNCERTAIN,
                confidence=0.65,
                title="Noticeable departure from your own baseline",
                summary=(
                    f"This text shifts notably away from your established prose profile "
                    f"(multivariate departure score {baselines.anomaly_score:.2f}), driven mainly by: "
                    f"{contributors}. Departures are not defects—they often mark a deliberate scene-mode "
                    f"change, a new POV voice, or an active stylistic experiment."
                ),
                tradeoffs=[
                    "Deliberate modulation creates range across scenes and chapters; unintended drift can signal a tonal break."
                ],
                measured_values={
                    "anomaly_score": baselines.anomaly_score,
                    "contributing_features": baselines.outlier_contributing_features,
                    "voice_distance_from_self": baselines.voice_distance_from_self,
                },
                abstained=False,
                priority_score=0.58 if fast_narr or academic else 0.48,
            )
        )

    # Sort observations by priority (high-constraint/actionable first, voice-bearing lower)
    observations.sort(key=lambda o: (-o.priority_score, -o.confidence))
    return observations
