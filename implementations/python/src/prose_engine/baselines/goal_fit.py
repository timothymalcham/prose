"""Goal-fit baseline: compares text features against declared communicative goals."""

from __future__ import annotations

from prose_engine.models.goals import (
    CommunicativePurpose,
    Conspicuousness,
    Genre,
    PacePreference,
    ReadingExpertise,
    TextFunction,
    WriterGoalProfile,
)
from prose_engine.models.metrics import DimensionSnapshot
from prose_engine.models.report import GoalFitAssessment


def evaluate_goal_fit(
    snapshot: DimensionSnapshot,
    goal: WriterGoalProfile,
    text_function: TextFunction = TextFunction.GENERAL,
) -> list[GoalFitAssessment]:
    """Assess functional alignment between measurements and the writer's declared goals."""
    assessments: list[GoalFitAssessment] = []

    # 1. Audience processing load vs syntactic complexity
    mdd = snapshot.syntax.mean_dependency_distance
    heavy_ratio = snapshot.syntax.embedded_heavy_sentence_ratio
    max_comfortable_mdd = {
        ReadingExpertise.ACCESSIBLE: 2.6,
        ReadingExpertise.GENERAL: 3.1,
        ReadingExpertise.EXPERIENCED_GENRE: 3.3,
        ReadingExpertise.LITERARY_ADVANCED: 4.1,
        ReadingExpertise.ACADEMIC_SPECIALIST: 4.3,
    }[goal.reading_expertise]

    if mdd > max_comfortable_mdd or heavy_ratio >= 0.25:
        alignment = "tradeoff" if goal.conspicuousness == Conspicuousness.FOREGROUNDED else "tension"
        detail = (
            f"Mean dependency distance ({mdd:.2f}) and heavily embedded long sentences "
            f"({heavy_ratio * 100:.0f}%) create elevated syntactic processing demand relative "
            f"to a {goal.reading_expertise.value.replace('_', ' ')} readership."
        )
    else:
        alignment = "aligned"
        detail = (
            f"Syntactic processing load (mean dependency distance {mdd:.2f}) sits comfortably "
            f"within range for {goal.reading_expertise.value.replace('_', ' ')} readers."
        )
    assessments.append(
        GoalFitAssessment(
            dimension="syntax",
            goal_aspect="audience_processing_load",
            alignment=alignment,
            detail=detail,
            measured={"mean_dependency_distance": mdd, "embedded_heavy_ratio": heavy_ratio},
        )
    )

    # 2. Pace alignment (accounting for scene text_function!)
    med_sl = snapshot.syntax.median_sentence_length
    action_ratio = snapshot.narrative.action_verb_ratio
    effective_fast = goal.pace == PacePreference.FAST or text_function == TextFunction.ACTION
    if effective_fast:
        if med_sl > 21.0 and snapshot.rhythm.short_sentence_ratio < 0.15:
            assessments.append(
                GoalFitAssessment(
                    dimension="rhythm",
                    goal_aspect="pace_momentum",
                    alignment="tension",
                    detail=(
                        f"Median sentence length ({med_sl:.1f} words) with few short sentences "
                        f"({snapshot.rhythm.short_sentence_ratio * 100:.0f}%) may feel slower than "
                        f"your target {goal.pace.value} pace."
                    ),
                    measured={
                        "median_sentence_length": med_sl,
                        "short_sentence_ratio": snapshot.rhythm.short_sentence_ratio,
                        "action_verb_ratio": action_ratio,
                    },
                )
            )
        else:
            assessments.append(
                GoalFitAssessment(
                    dimension="rhythm",
                    goal_aspect="pace_momentum",
                    alignment="aligned",
                    detail=(
                        f"Sentence cadence (median {med_sl:.1f} words, {snapshot.rhythm.short_sentence_ratio * 100:.0f}% "
                        f"short sentences) supports brisk forward momentum."
                    ),
                    measured={"median_sentence_length": med_sl, "action_verb_ratio": action_ratio},
                )
            )

    # 3. Informational density & exposition tolerance
    nom_rate = snapshot.register_profile.nominalization_per_100_words
    cnp_ratio = snapshot.syntax.complex_noun_phrase_ratio
    info_axis = snapshot.register_profile.informational_vs_involved
    if goal.exposition_tolerance <= 0.45 and (nom_rate >= 4.0 or cnp_ratio >= 0.22):
        assessments.append(
            GoalFitAssessment(
                dimension="register",
                goal_aspect="exposition_density",
                alignment="tension",
                detail=(
                    f"High nominalization rate ({nom_rate:.1f}/100 words) and complex noun phrases "
                    f"({cnp_ratio * 100:.0f}%) create dense expository texture relative to your "
                    f"lower exposition preference ({goal.exposition_tolerance:.2f})."
                ),
                measured={
                    "nominalization_rate": nom_rate,
                    "complex_np_ratio": cnp_ratio,
                    "informational_vs_involved": info_axis,
                },
            )
        )
    elif goal.exposition_tolerance >= 0.75:
        if info_axis >= 0.5:
            assessments.append(
                GoalFitAssessment(
                    dimension="register",
                    goal_aspect="exposition_density",
                    alignment="aligned",
                    detail=(
                        f"Informational density ({info_axis:+.2f}) and nominal expression "
                        f"({nom_rate:.1f}/100 words) fit an analytical/expository register."
                    ),
                    measured={"informational_vs_involved": info_axis, "nominalization_rate": nom_rate},
                )
            )
        else:
            assessments.append(
                GoalFitAssessment(
                    dimension="register",
                    goal_aspect="exposition_density",
                    alignment="tradeoff",
                    detail=(
                        f"Register leans conversational/involved ({info_axis:+.2f}) rather than "
                        f"informationally dense; this increases accessibility while lowering formal scholarly tone."
                    ),
                    measured={"informational_vs_involved": info_axis, "nominalization_rate": nom_rate},
                )
            )

    # 4. Ambiguity tolerance vs ambiguous pronoun rate
    ambig_rate = snapshot.cohesion.ambiguous_pronoun_rate_per_100_sents
    if snapshot.cohesion.ambiguous_pronoun_count > 0:
        threshold = 12.0 if goal.ambiguity_tolerance >= 0.7 else 5.0
        if ambig_rate > threshold:
            assessments.append(
                GoalFitAssessment(
                    dimension="cohesion",
                    goal_aspect="referential_clarity",
                    alignment="tension",
                    detail=(
                        f"Detected {snapshot.cohesion.ambiguous_pronoun_count} pronoun(s) with "
                        f"multiple competing antecedents ({ambig_rate:.1f} per 100 sentences), "
                        f"which may strain clarity given your ambiguity tolerance ({goal.ambiguity_tolerance:.2f})."
                    ),
                    measured={
                        "ambiguous_pronoun_count": snapshot.cohesion.ambiguous_pronoun_count,
                        "ambiguous_pronoun_rate": ambig_rate,
                    },
                )
            )

    # 5. Scholarly / expository signposting & evidence grounding
    is_scholarly = goal.genre in {Genre.ACADEMIC_HISTORY, Genre.ACADEMIC_GENERAL} or goal.purpose in {
        CommunicativePurpose.HISTORICAL_ANALYSIS,
        CommunicativePurpose.PERSUADE_ARGUE,
    }
    if is_scholarly and snapshot.surface.paragraph_count >= 3:
        trans_ratio = snapshot.discourse.explicit_paragraph_transition_ratio
        ev_rate = snapshot.discourse.evidence_citation_marker_rate
        if trans_ratio < 0.2:
            assessments.append(
                GoalFitAssessment(
                    dimension="discourse",
                    goal_aspect="argumentative_signposting",
                    alignment="tradeoff",
                    detail=(
                        f"Only {trans_ratio * 100:.0f}% of paragraph openings carry explicit "
                        f"discourse transitions; scholarly readers often benefit from clearer structural signposting."
                    ),
                    measured={"explicit_paragraph_transition_ratio": trans_ratio, "evidence_marker_rate": ev_rate},
                )
            )
        else:
            assessments.append(
                GoalFitAssessment(
                    dimension="discourse",
                    goal_aspect="argumentative_signposting",
                    alignment="aligned",
                    detail=(
                        f"Explicit paragraph signposting ({trans_ratio * 100:.0f}%) and evidence markers "
                        f"({ev_rate:.2f}/100 words) support structured analytical prose."
                    ),
                    measured={"explicit_paragraph_transition_ratio": trans_ratio, "evidence_marker_rate": ev_rate},
                )
            )

    # 6. Conspicuousness vs foregrounding
    fg = snapshot.foregrounding.foregrounding_density
    if goal.conspicuousness == Conspicuousness.TRANSPARENT and fg > 0.45:
        assessments.append(
            GoalFitAssessment(
                dimension="foregrounding",
                goal_aspect="linguistic_conspicuousness",
                alignment="tradeoff",
                detail=(
                    f"Elevated foregrounding density ({fg:.2f} marked devices/sentence) calls attention "
                    f"to the language itself; verify this fits your transparent-prose preference."
                ),
                measured={"foregrounding_density": fg},
            )
        )
    elif goal.conspicuousness == Conspicuousness.FOREGROUNDED and fg >= 0.15:
        assessments.append(
            GoalFitAssessment(
                dimension="foregrounding",
                goal_aspect="linguistic_conspicuousness",
                alignment="aligned",
                detail=(
                    f"Recurring stylistic foregrounding ({fg:.2f} marked devices/sentence) aligns "
                    f"with your goal of voice-forward, expressive prose."
                ),
                measured={"foregrounding_density": fg},
            )
        )

    return assessments
