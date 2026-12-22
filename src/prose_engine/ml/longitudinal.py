"""Longitudinal style tracking & change-point detection.

Models how a writer's prose evolves over time and across contexts, explicitly
distinguishing:
  - STABLE_SIGNATURE: consistent across time and contexts
  - CONTROLLED_RANGE: systematically modulated by scene/text function or project
  - RECENT_EXPERIMENT: meaningful shift/change-point in a stylistic feature
  - POSSIBLE_REGRESSION: upward drift in error/ambiguity/overload indicators
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from prose_engine.models.evidence import FeatureTrajectoryLabel
from prose_engine.models.profile import DocumentRecord, FeatureEvolution

LONGITUDINAL_FEATURES: tuple[str, ...] = (
    "surface.flags_per_1k",
    "lexical.mattr",
    "lexical.rare_word_ratio",
    "lexical.local_repetition_rate",
    "syntax.median_sentence_length",
    "syntax.sentence_length_iqr",
    "syntax.mean_dependency_distance",
    "syntax.complex_np_ratio",
    "syntax.embedded_heavy_ratio",
    "syntax.passive_voice_ratio",
    "syntax.fragment_ratio",
    "cohesion.adjacent_overlap",
    "cohesion.ambiguous_pronoun_rate",
    "discourse.explicit_transition_ratio",
    "rhythm.sentence_length_cv",
    "rhythm.short_sentence_ratio",
    "foregrounding.initial_conjunction_ratio",
    "foregrounding.density",
    "narrative.dialogue_char_ratio",
    "narrative.action_verb_ratio",
    "register.informational_vs_involved",
    "register.nominalization_rate",
    "voice.emdash_per_1k",
    "voice.parenthetical_per_1k",
)

# Features where a sustained upward shift (without intentionality evidence)
# warrants surfacing as a POSSIBLE_REGRESSION rather than neutral experiment.
REGRESSION_WATCH_FEATURES: frozenset[str] = frozenset({
    "surface.flags_per_1k",
    "cohesion.ambiguous_pronoun_rate",
    "syntax.embedded_heavy_ratio",
    "lexical.local_repetition_rate",
})


def detect_change_points(series: np.ndarray, min_segment: int = 2, z_threshold: float = 1.65) -> list[int]:
    """Single-level binary-segmentation mean-shift change-point detector.

    Returns indices where a statistically meaningful shift occurs between the
    preceding segment and the following segment.
    """
    n = len(series)
    if n < 2 * min_segment + 1:
        return []

    global_std = float(np.std(series))
    if global_std < 1e-6:
        return []

    best_idx = -1
    best_score = 0.0
    for split in range(min_segment, n - min_segment + 1):
        left = series[:split]
        right = series[split:]
        pooled_std = float(np.sqrt(0.5 * (np.var(left) + np.var(right))))
        denom = max(pooled_std, 0.25 * global_std, 1e-5)
        score = abs(float(np.mean(right)) - float(np.mean(left))) / denom
        # Adjust slightly by effective sample size
        eff_n = np.sqrt((len(left) * len(right)) / n)
        weighted = score * min(1.5, eff_n / 1.5)
        if weighted > best_score:
            best_score = weighted
            best_idx = split

    if best_idx != -1 and best_score >= z_threshold:
        return [best_idx]
    return []


class LongitudinalTracker:
    """Tracks feature trajectories chronologically and across writing contexts."""

    def analyze(
        self,
        documents: list[DocumentRecord],
        protected_feature_keys: set[str] | None = None,
    ) -> dict[str, FeatureEvolution]:
        protected = protected_feature_keys or set()
        # Sort chronologically
        ordered = sorted(documents, key=lambda d: d.metadata.timestamp)
        len(ordered)
        evolutions: dict[str, FeatureEvolution] = {}

        for feat in LONGITUDINAL_FEATURES:
            vals = [d.feature_vector[feat] for d in ordered if feat in d.feature_vector]
            if not vals:
                continue

            arr = np.array(vals, dtype=float)
            cur = float(arr[-1])
            med = float(np.median(arr))
            q25, q75 = np.percentile(arr, [25, 75])
            iqr = float(q75 - q25)

            # Context-stratified medians (by text_function)
            ctx_groups: dict[str, list[float]] = defaultdict(list)
            for d in ordered:
                if feat in d.feature_vector:
                    ctx_groups[d.metadata.text_function.value].append(d.feature_vector[feat])
            by_ctx_medians = {
                ctx: round(float(np.median(v)), 4) for ctx, v in ctx_groups.items() if len(v) >= 1
            }

            if len(arr) < 3:
                evolutions[feat] = FeatureEvolution(
                    feature_key=feat,
                    trajectory_label=FeatureTrajectoryLabel.INSUFFICIENT_DATA,
                    sample_count=len(arr),
                    current_value=round(cur, 4),
                    historical_median=round(med, 4),
                    historical_iqr=round(iqr, 4),
                    by_context_medians=by_ctx_medians,
                    interpretation="Need at least 3 analyzed texts to establish a reliable longitudinal trajectory.",
                )
                continue

            # Robust trend via Spearman correlation + linear slope
            x = np.arange(len(arr), dtype=float)
            slope = float(np.polyfit(x, arr, 1)[0]) if float(np.std(arr)) > 1e-9 else 0.0
            if float(np.std(arr)) > 1e-9:
                rho, p_val = spearmanr(x, arr)
                rho = 0.0 if np.isnan(rho) else float(rho)
                p_val = 1.0 if np.isnan(p_val) else float(p_val)
            else:
                rho, p_val = 0.0, 1.0

            cps = detect_change_points(arr)

            # Check whether variance is systematically explained by context (eta-squared / between-context spread)
            controlled_by_context = False
            multi_ctx = [v for v in ctx_groups.values() if len(v) >= 2]
            if len(multi_ctx) >= 2 and float(np.var(arr)) > 1e-8:
                total_var = float(np.var(arr))
                within_vars = [float(np.var(v)) * len(v) for v in multi_ctx]
                n_multi = sum(len(v) for v in multi_ctx)
                within_var = sum(within_vars) / max(1, n_multi)
                eta_sq = max(0.0, 1.0 - (within_var / total_var))
                if eta_sq >= 0.42:
                    controlled_by_context = True

            # Relative dispersion
            rel_iqr = iqr / max(abs(med), 0.15)
            has_recent_shift = bool(
                (cps and cps[-1] >= len(arr) - max(2, len(arr) // 3))
                or (abs(rho) >= 0.65 and p_val <= 0.12)
            )
            recent_increase = slope > 0 and (
                (len(arr) >= 4 and float(np.mean(arr[-2:])) > float(np.mean(arr[:-2])) + 0.5 * max(iqr, float(np.std(arr)), 1e-4))
                or (rho >= 0.65 and p_val <= 0.12)
            )

            # Classify trajectory
            if controlled_by_context and not (feat in REGRESSION_WATCH_FEATURES and recent_increase):
                label = FeatureTrajectoryLabel.CONTROLLED_RANGE
                interp = (
                    f"Modulates systematically across writing contexts ({', '.join(by_ctx_medians.keys())}), "
                    f"suggesting deliberate stylistic range rather than inconsistency."
                )
            elif feat in REGRESSION_WATCH_FEATURES and recent_increase and feat not in protected:
                label = FeatureTrajectoryLabel.POSSIBLE_REGRESSION
                interp = (
                    f"Upward shift observed in recent drafts (median {med:.2f} -> current {cur:.2f}); "
                    f"worth checking whether this reflects draft speed or unintended friction."
                )
            elif has_recent_shift:
                label = FeatureTrajectoryLabel.RECENT_EXPERIMENT
                direction = "increased" if slope > 0 else "decreased"
                interp = (
                    f"Measurable recent shift ({direction}; median {med:.2f} -> current {cur:.2f}). "
                    f"Treated as an evolving experiment rather than a defect."
                )
            elif rel_iqr <= 0.40 or float(np.std(arr)) <= 0.05:
                label = FeatureTrajectoryLabel.STABLE_SIGNATURE
                interp = (
                    f"Remains notably steady across {len(arr)} texts (median {med:.2f}, IQR {iqr:.2f}), "
                    f"behaving like a stable part of your prose baseline."
                )
            else:
                label = FeatureTrajectoryLabel.CONTROLLED_RANGE
                interp = (
                    f"Varies across drafts (median {med:.2f}, IQR {iqr:.2f}) without a single "
                    f"monotonic drift."
                )

            evolutions[feat] = FeatureEvolution(
                feature_key=feat,
                trajectory_label=label,
                sample_count=len(arr),
                current_value=round(cur, 4),
                historical_median=round(med, 4),
                historical_iqr=round(iqr, 4),
                trend_slope=round(slope, 5),
                trend_spearman_r=round(rho, 4),
                change_point_indices=cps,
                by_context_medians=by_ctx_medians,
                interpretation=interp,
            )

        return evolutions
