"""Unsupervised stylistic mode discovery via scikit-learn clustering.

Discovers recurring stylistic registers/modes inside a writer's own corpus
(e.g., brisk action vs reflective exposition) without imposing external norms.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from prose_engine.models.profile import DocumentRecord, StylisticMode

MODE_FEATURES: tuple[str, ...] = (
    "syntax.median_sentence_length",
    "syntax.mean_dependency_distance",
    "syntax.fragment_ratio",
    "syntax.complex_np_ratio",
    "rhythm.short_sentence_ratio",
    "rhythm.sentence_length_cv",
    "narrative.dialogue_char_ratio",
    "narrative.action_verb_ratio",
    "register.informational_vs_involved",
    "register.nominalization_rate",
    "foregrounding.density",
    "lexical.rare_word_ratio",
)

_FEATURE_LABELS_HIGH: dict[str, str] = {
    "syntax.median_sentence_length": "Longer-Sentence",
    "syntax.mean_dependency_distance": "Layered-Syntax",
    "syntax.fragment_ratio": "Fragmented",
    "syntax.complex_np_ratio": "Dense-NP",
    "rhythm.short_sentence_ratio": "Brisk-Cadence",
    "rhythm.sentence_length_cv": "Varied-Rhythm",
    "narrative.dialogue_char_ratio": "Dialogue-Forward",
    "narrative.action_verb_ratio": "Action-Driven",
    "register.informational_vs_involved": "Analytical/Expository",
    "register.nominalization_rate": "Abstract/Nominal",
    "foregrounding.density": "Foregrounded/Lyrical",
    "lexical.rare_word_ratio": "Elaborate-Lexis",
}

_FEATURE_LABELS_LOW: dict[str, str] = {
    "syntax.median_sentence_length": "Compact-Sentence",
    "register.informational_vs_involved": "Involved/Intimate",
    "narrative.dialogue_char_ratio": "Narration-Heavy",
}


def _name_cluster(distinguishing: dict[str, float], fallback_idx: int) -> str:
    tags: list[str] = []
    for feat, z in sorted(distinguishing.items(), key=lambda kv: -abs(kv[1])):
        if z >= 0.55 and feat in _FEATURE_LABELS_HIGH:
            tags.append(_FEATURE_LABELS_HIGH[feat])
        elif z <= -0.55 and feat in _FEATURE_LABELS_LOW:
            tags.append(_FEATURE_LABELS_LOW[feat])
        if len(tags) >= 2:
            break
    if not tags:
        return f"Stylistic Mode {fallback_idx + 1}"
    return " / ".join(tags)


class StylisticModeDiscoverer:
    """Discovers and assigns recurring stylistic modes using KMeans + silhouette."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def discover(self, documents: list[DocumentRecord]) -> list[StylisticMode]:
        n_docs = len(documents)
        if n_docs < 4:
            return []

        features = [f for f in MODE_FEATURES if all(f in d.feature_vector for d in documents)]
        if len(features) < 3:
            return []

        X = np.array([[d.feature_vector[f] for f in features] for d in documents], dtype=float)
        # Drop constant columns to prevent zero-variance scaling noise
        col_std = np.std(X, axis=0)
        active_idx = [i for i, s in enumerate(col_std) if s > 1e-6]
        if len(active_idx) < 2:
            return []

        active_features = [features[i] for i in active_idx]
        X_act = X[:, active_idx]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_act)

        n_unique = len(np.unique(np.round(X_scaled, 6), axis=0))
        if n_unique < 2:
            return []

        max_k = min(4, n_unique, n_docs - 1)
        if max_k < 2:
            return []
        best_k = 2
        best_sil = -1.0
        best_labels: np.ndarray | None = None

        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
            labels = km.fit_predict(X_scaled)
            if len(set(labels)) < 2:
                continue
            sil = float(silhouette_score(X_scaled, labels))
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_labels = labels

        if best_labels is None or best_sil < 0.12:
            return []

        modes: list[StylisticMode] = []
        for cluster_id in range(best_k):
            member_indices = [i for i, lbl in enumerate(best_labels) if lbl == cluster_id]
            if not member_indices:
                continue
            member_docs = [documents[i] for i in member_indices]
            mean_scaled = np.mean(X_scaled[member_indices], axis=0)
            mean_raw = np.mean(X_act[member_indices], axis=0)

            distinguishing = {
                active_features[j]: round(float(mean_scaled[j]), 3)
                for j in np.argsort(-np.abs(mean_scaled))[:5]
                if abs(mean_scaled[j]) >= 0.45
            }
            centroid = {active_features[j]: round(float(mean_raw[j]), 4) for j in range(len(active_features))}
            func_counts = Counter(d.metadata.text_function.value for d in member_docs)
            dom_funcs = [f for f, _ in func_counts.most_common(2)]

            label = _name_cluster(distinguishing, cluster_id)
            modes.append(
                StylisticMode(
                    mode_id=f"mode_{cluster_id + 1}",
                    label=label,
                    document_ids=[d.document_id for d in member_docs],
                    dominant_functions=dom_funcs,
                    distinguishing_features=distinguishing,
                    centroid=centroid,
                )
            )

        return modes

    def assign_mode(
        self,
        feature_vector: dict[str, float],
        modes: list[StylisticMode],
        history: list[DocumentRecord],
    ) -> str | None:
        if not modes or len(history) < 4:
            return None

        best_label = None
        best_dist = float("inf")

        for mode in modes:
            shared = [f for f in mode.centroid if f in feature_vector]
            if len(shared) < 2:
                continue
            hist_vals = {
                f: np.std([d.feature_vector[f] for d in history if f in d.feature_vector])
                for f in shared
            }
            diffs = [
                ((feature_vector[f] - mode.centroid[f]) / max(hist_vals[f], 1e-4)) ** 2
                for f in shared
            ]
            dist = float(np.sqrt(np.mean(diffs)))
            if dist < best_dist:
                best_dist = dist
                best_label = mode.label

        return best_label
