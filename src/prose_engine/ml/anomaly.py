"""Non-generative anomaly/deviation detection against a writer's own baseline.

Uses scikit-learn's IsolationForest for larger writer corpora (>=6 documents)
and robust multivariate MAD distance for smaller corpora (2-5 documents).
A baseline departure is never treated as an error by itself—it signals where
the current passage shifts away from the writer's established habits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from prose_engine.models.profile import DocumentRecord

ANOMALY_FEATURES: tuple[str, ...] = (
    "syntax.median_sentence_length",
    "syntax.mean_dependency_distance",
    "syntax.complex_np_ratio",
    "syntax.fragment_ratio",
    "syntax.passive_voice_ratio",
    "lexical.mattr",
    "lexical.rare_word_ratio",
    "cohesion.adjacent_overlap",
    "rhythm.sentence_length_cv",
    "foregrounding.density",
    "narrative.dialogue_char_ratio",
    "narrative.action_verb_ratio",
    "register.informational_vs_involved",
    "register.nominalization_rate",
)


@dataclass
class AnomalyResult:
    score: float  # Higher = more unusual relative to writer's own corpus (0..1 normalized)
    is_outlier: bool
    contributing_features: list[str]


class BaselineAnomalyDetector:
    """Detects multivariate stylistic departures from a writer's corpus."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def score_against_history(
        self,
        current_vector: dict[str, float],
        history: list[DocumentRecord],
    ) -> AnomalyResult | None:
        if len(history) < 2:
            return None

        features = [f for f in ANOMALY_FEATURES if f in current_vector and all(f in d.feature_vector for d in history)]
        if len(features) < 3:
            return None

        X_hist = np.array([[d.feature_vector[f] for f in features] for d in history], dtype=float)
        x_cur = np.array([[current_vector[f] for f in features]], dtype=float)

        # Compute per-feature robust z-scores for interpretable attribution
        medians = np.median(X_hist, axis=0)
        mads = np.median(np.abs(X_hist - medians), axis=0)
        stds = np.std(X_hist, axis=0)
        scales = np.maximum(np.maximum(1.4826 * mads, stds), 1e-3)
        z_vec = np.abs((x_cur[0] - medians) / scales)

        ranked_idx = np.argsort(-z_vec)
        contributors = [features[i] for i in ranked_idx[:4] if z_vec[i] >= 1.5]

        if len(history) >= 6:
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X_hist)
            x_cur_scaled = scaler.transform(x_cur)
            model = IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=self.random_state,
            )
            model.fit(X_scaled)
            # decision_function: >0 inlier, <0 outlier
            raw_decision = float(model.decision_function(x_cur_scaled)[0])
            is_outlier = bool(model.predict(x_cur_scaled)[0] == -1)
            # Map raw_decision roughly [-0.3, 0.3] -> anomaly score [1.0, 0.0]
            norm_score = float(np.clip(0.5 - raw_decision * 1.8, 0.0, 1.0))
        else:
            # Small-corpus robust multivariate distance (RMS of top-k robust z-scores)
            top_z = np.sort(z_vec)[-min(5, len(z_vec)) :]
            rms_z = float(np.sqrt(np.mean(top_z**2)))
            norm_score = float(np.clip(rms_z / 4.5, 0.0, 1.0))
            is_outlier = rms_z >= 2.4

        return AnomalyResult(
            score=round(norm_score, 4),
            is_outlier=is_outlier,
            contributing_features=contributors,
        )
