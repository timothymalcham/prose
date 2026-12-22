"""Goal-conditioned reference distributions (distributional bands, never centroids).

Provides empirical ranges (band_low, typical_low, typical_high, band_high)
across registers and genres, modulated by audience expertise, pace, and
conspicuousness goals. Being outside a band is contextual information—not
automatically a defect.
"""

from __future__ import annotations

from dataclasses import dataclass

from prose_engine.models.goals import (
    Conspicuousness,
    Genre,
    PacePreference,
    ReadingExpertise,
    WriterGoalProfile,
)
from prose_engine.models.metrics import DimensionSnapshot
from prose_engine.models.report import ReferenceBandPosition


@dataclass(frozen=True)
class FeatureBand:
    band_low: float
    typical_low: float
    typical_high: float
    band_high: float


# Reference ranges per genre archetype.
# Each entry maps feature_key -> FeatureBand(band_low, typical_low, typical_high, band_high)
_BASE_FICTION: dict[str, FeatureBand] = {
    "syntax.median_sentence_length": FeatureBand(7.0, 11.0, 18.0, 25.0),
    "syntax.mean_dependency_distance": FeatureBand(1.7, 2.0, 2.9, 3.6),
    "syntax.complex_np_ratio": FeatureBand(0.01, 0.04, 0.16, 0.28),
    "syntax.fragment_ratio": FeatureBand(0.0, 0.02, 0.14, 0.28),
    "syntax.passive_voice_ratio": FeatureBand(0.0, 0.02, 0.10, 0.18),
    "lexical.mattr": FeatureBand(0.62, 0.70, 0.84, 0.92),
    "lexical.rare_word_ratio": FeatureBand(0.05, 0.12, 0.35, 0.50),
    "cohesion.ambiguous_pronoun_rate": FeatureBand(0.0, 0.0, 6.0, 14.0),
    "narrative.dialogue_char_ratio": FeatureBand(0.05, 0.15, 0.48, 0.70),
    "register.informational_vs_involved": FeatureBand(-3.5, -2.0, 0.8, 2.2),
    "register.nominalization_rate": FeatureBand(0.2, 0.8, 2.8, 4.5),
    "rhythm.sentence_length_cv": FeatureBand(0.25, 0.40, 0.75, 1.05),
}

_GENRE_OVERRIDES: dict[Genre, dict[str, FeatureBand]] = {
    Genre.YA_FANTASY: {
        "syntax.median_sentence_length": FeatureBand(7.0, 10.0, 16.0, 22.0),
        "syntax.mean_dependency_distance": FeatureBand(1.6, 1.9, 2.7, 3.3),
        "syntax.complex_np_ratio": FeatureBand(0.01, 0.03, 0.14, 0.24),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.03, 0.16, 0.30),
        "register.informational_vs_involved": FeatureBand(-4.0, -2.5, 0.3, 1.6),
        "register.nominalization_rate": FeatureBand(0.2, 0.6, 2.2, 3.8),
        "narrative.dialogue_char_ratio": FeatureBand(0.10, 0.20, 0.52, 0.72),
    },
    Genre.MIDDLE_GRADE: {
        "syntax.median_sentence_length": FeatureBand(6.0, 8.0, 14.0, 19.0),
        "syntax.mean_dependency_distance": FeatureBand(1.5, 1.8, 2.5, 3.0),
        "lexical.rare_word_ratio": FeatureBand(0.02, 0.08, 0.25, 0.38),
        "register.nominalization_rate": FeatureBand(0.0, 0.4, 1.6, 2.8),
    },
    Genre.LITERARY_FICTION: {
        "syntax.median_sentence_length": FeatureBand(7.0, 11.0, 22.0, 34.0),
        "syntax.mean_dependency_distance": FeatureBand(1.8, 2.2, 3.4, 4.5),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.02, 0.22, 0.40),
        "lexical.mattr": FeatureBand(0.68, 0.75, 0.89, 0.96),
        "rhythm.sentence_length_cv": FeatureBand(0.30, 0.48, 0.90, 1.30),
    },
    Genre.ACADEMIC_HISTORY: {
        "syntax.median_sentence_length": FeatureBand(14.0, 19.0, 30.0, 40.0),
        "syntax.mean_dependency_distance": FeatureBand(2.2, 2.7, 4.0, 4.8),
        "syntax.complex_np_ratio": FeatureBand(0.08, 0.14, 0.34, 0.48),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.0, 0.03, 0.08),
        "syntax.passive_voice_ratio": FeatureBand(0.04, 0.10, 0.28, 0.42),
        "lexical.rare_word_ratio": FeatureBand(0.20, 0.30, 0.58, 0.72),
        "cohesion.ambiguous_pronoun_rate": FeatureBand(0.0, 0.0, 4.0, 10.0),
        "discourse.explicit_transition_ratio": FeatureBand(0.10, 0.25, 0.75, 1.0),
        "discourse.evidence_marker_rate": FeatureBand(0.2, 0.6, 3.5, 6.0),
        "register.informational_vs_involved": FeatureBand(0.5, 1.5, 4.8, 7.0),
        "register.nominalization_rate": FeatureBand(2.0, 3.5, 8.5, 12.0),
        "narrative.dialogue_char_ratio": FeatureBand(0.0, 0.0, 0.05, 0.15),
    },
    Genre.ACADEMIC_GENERAL: {
        "syntax.median_sentence_length": FeatureBand(13.0, 18.0, 28.0, 38.0),
        "syntax.mean_dependency_distance": FeatureBand(2.2, 2.6, 3.9, 4.7),
        "syntax.complex_np_ratio": FeatureBand(0.08, 0.14, 0.32, 0.45),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.0, 0.03, 0.08),
        "discourse.explicit_transition_ratio": FeatureBand(0.10, 0.25, 0.75, 1.0),
        "register.informational_vs_involved": FeatureBand(0.5, 1.4, 4.5, 6.5),
        "register.nominalization_rate": FeatureBand(2.0, 3.2, 8.0, 11.5),
    },
    Genre.TECHNICAL_NONFICTION: {
        "syntax.median_sentence_length": FeatureBand(10.0, 13.0, 22.0, 30.0),
        "syntax.mean_dependency_distance": FeatureBand(1.9, 2.3, 3.3, 4.0),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.0, 0.05, 0.10),
        "cohesion.ambiguous_pronoun_rate": FeatureBand(0.0, 0.0, 3.0, 8.0),
        "discourse.explicit_transition_ratio": FeatureBand(0.15, 0.30, 0.75, 1.0),
        "register.informational_vs_involved": FeatureBand(0.0, 0.8, 3.5, 5.5),
        "register.nominalization_rate": FeatureBand(1.2, 2.2, 6.0, 9.0),
    },
    Genre.PERSONAL_ESSAY: {
        "syntax.median_sentence_length": FeatureBand(9.0, 13.0, 23.0, 32.0),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.02, 0.16, 0.30),
        "register.informational_vs_involved": FeatureBand(-3.5, -2.0, 1.5, 3.0),
    },
    Genre.THRILLER_MYSTERY: {
        "syntax.median_sentence_length": FeatureBand(6.0, 9.0, 15.0, 21.0),
        "syntax.mean_dependency_distance": FeatureBand(1.6, 1.9, 2.6, 3.2),
        "syntax.fragment_ratio": FeatureBand(0.0, 0.03, 0.18, 0.32),
        "register.nominalization_rate": FeatureBand(0.2, 0.5, 2.0, 3.5),
    },
}


def get_reference_bands(goal: WriterGoalProfile) -> dict[str, FeatureBand]:
    """Return goal-modulated reference bands for the writer's genre & intent."""
    bands = dict(_BASE_FICTION)
    if goal.genre in _GENRE_OVERRIDES:
        bands.update(_GENRE_OVERRIDES[goal.genre])

    # Modulate bands based on pace, audience expertise, and conspicuousness
    if goal.pace == PacePreference.FAST:
        sl = bands["syntax.median_sentence_length"]
        bands["syntax.median_sentence_length"] = FeatureBand(
            max(5.0, sl.band_low - 1.5),
            max(7.0, sl.typical_low - 1.5),
            max(12.0, sl.typical_high - 2.0),
            max(16.0, sl.band_high - 2.5),
        )
    elif goal.pace == PacePreference.DELIBERATELY_SLOW:
        sl = bands["syntax.median_sentence_length"]
        bands["syntax.median_sentence_length"] = FeatureBand(
            sl.band_low + 1.0, sl.typical_low + 2.0, sl.typical_high + 4.0, sl.band_high + 6.0
        )

    if goal.reading_expertise == ReadingExpertise.ACCESSIBLE:
        mdd = bands["syntax.mean_dependency_distance"]
        bands["syntax.mean_dependency_distance"] = FeatureBand(
            mdd.band_low, mdd.typical_low, min(mdd.typical_high, 2.6), min(mdd.band_high, 3.2)
        )
    elif goal.reading_expertise in {ReadingExpertise.LITERARY_ADVANCED, ReadingExpertise.ACADEMIC_SPECIALIST}:
        mdd = bands["syntax.mean_dependency_distance"]
        bands["syntax.mean_dependency_distance"] = FeatureBand(
            mdd.band_low, mdd.typical_low, max(mdd.typical_high, 3.6), max(mdd.band_high, 4.6)
        )

    if goal.conspicuousness == Conspicuousness.FOREGROUNDED:
        fr = bands["syntax.fragment_ratio"]
        bands["syntax.fragment_ratio"] = FeatureBand(
            fr.band_low, fr.typical_low, max(fr.typical_high, 0.24), max(fr.band_high, 0.42)
        )

    return bands


def evaluate_reference_bands(
    snapshot: DimensionSnapshot,
    goal: WriterGoalProfile,
) -> list[ReferenceBandPosition]:
    """Locate the document's metrics relative to its goal-conditioned reference bands."""
    fv = snapshot.to_feature_vector()
    bands = get_reference_bands(goal)
    positions: list[ReferenceBandPosition] = []

    for feat, band in bands.items():
        if feat not in fv:
            continue
        val = fv[feat]
        if val < band.band_low:
            pos = "below_band"
        elif val < band.typical_low:
            pos = "low_typical"
        elif val <= band.typical_high:
            pos = "within_typical"
        elif val <= band.band_high:
            pos = "high_typical"
        else:
            pos = "above_band"

        positions.append(
            ReferenceBandPosition(
                feature_key=feat,
                current_value=round(val, 4),
                reference_genre=goal.genre.value,
                band_low=band.band_low,
                typical_low=band.typical_low,
                typical_high=band.typical_high,
                band_high=band.band_high,
                position=pos,
            )
        )

    return positions
