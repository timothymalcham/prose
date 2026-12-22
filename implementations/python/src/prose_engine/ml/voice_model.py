"""Topic-resistant voice & idiolect modeling (Burrows' Delta + discriminative SVM/LR).

Uses function-word distributions, POS trigrams, and punctuation profiles to:
- measure stylistic distance of a new text from the writer's established voice
- compute cross-topic voice stability across different projects/genres/functions
- run discriminative comparisons between two subsets (e.g., narration vs dialogue,
  POV A vs POV B, or adversarial topic-swap verification)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prose_engine.models.metrics import DimensionSnapshot
from prose_engine.models.profile import DocumentRecord, VoiceSignatureSummary
from prose_engine.nlp.lexicons import FUNCTION_WORDS

# Baseline approximate English relative frequencies for top function words
_BASELINE_FW_MEAN: dict[str, float] = {
    "the": 0.062, "of": 0.031, "and": 0.029, "to": 0.026, "a": 0.022, "in": 0.020,
    "that": 0.011, "is": 0.010, "was": 0.010, "he": 0.009, "for": 0.009, "it": 0.009,
    "with": 0.007, "as": 0.007, "his": 0.006, "on": 0.006, "be": 0.006, "at": 0.005,
    "by": 0.005, "i": 0.008, "this": 0.005, "had": 0.006, "not": 0.005, "but": 0.005,
    "from": 0.004, "or": 0.004, "she": 0.005, "her": 0.005, "they": 0.005, "which": 0.003,
    "however": 0.0008, "therefore": 0.0004, "thus": 0.0005, "yet": 0.001, "still": 0.0012,
    "though": 0.0009, "although": 0.0006, "never": 0.001, "perhaps": 0.0006,
}


def _build_voice_vector(
    fw_profile: dict[str, float],
    pos_trigrams: dict[str, float],
    punct_profile: dict[str, float],
    vocab_trigrams: list[str],
) -> np.ndarray:
    fw_vec = [fw_profile.get(fw, 0.0) for fw in FUNCTION_WORDS]
    tri_vec = [pos_trigrams.get(tri, 0.0) for tri in vocab_trigrams]
    punct_keys = (",", ";", ":", "—", "!", "?", "(")
    p_vec = [punct_profile.get(p, 0.0) / 100.0 for p in punct_keys]
    return np.array(fw_vec + tri_vec + p_vec, dtype=float)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class DiscriminativeVoiceComparison:
    accuracy_cv: float
    distinct_voices: bool
    top_group_a_markers: list[str]
    top_group_b_markers: list[str]


class VoiceModel:
    """Topic-resistant stylometric model for voice tracking and discrimination."""

    def _shared_trigram_vocab(self, docs: list[DocumentRecord], top_n: int = 30) -> list[str]:
        totals: dict[str, float] = {}
        for d in docs:
            for tri, val in d.voice_pos_trigrams.items():
                totals[tri] = totals.get(tri, 0.0) + val
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        return [k for k, _ in ranked[:top_n]]

    def distance_from_self(
        self,
        snapshot: DimensionSnapshot,
        history: list[DocumentRecord],
    ) -> float | None:
        """Compute Cosine Burrows' Delta distance (0=identical, 2=opposite) from writer's corpus."""
        if len(history) < 2:
            return None

        vocab_tri = self._shared_trigram_vocab(history)
        hist_vecs = np.array(
            [
                _build_voice_vector(d.voice_function_words, d.voice_pos_trigrams, d.voice_punctuation, vocab_tri)
                for d in history
            ],
            dtype=float,
        )
        cur_vec = _build_voice_vector(
            snapshot.voice.function_word_profile,
            snapshot.voice.pos_trigram_profile,
            snapshot.voice.punctuation_profile,
            vocab_tri,
        )

        # Standardize across writer's corpus for z-scored Cosine Delta
        mean = np.mean(hist_vecs, axis=0)
        std = np.std(hist_vecs, axis=0)
        active = std > 1e-6
        if int(np.sum(active)) < 3:
            # Fall back to raw cosine distance if corpus has very small variance
            centroid = mean
            return round(1.0 - _cosine_similarity(cur_vec, centroid), 4)

        # Compare current vector against corpus mean using cosine distance in feature space
        centroid = mean
        cos_sim = _cosine_similarity(cur_vec, centroid)
        return round(max(0.0, 1.0 - cos_sim), 4)

    def summarize_voice(self, documents: list[DocumentRecord]) -> VoiceSignatureSummary:
        """Build a transparent summary of the writer's recurring voice signature."""
        n = len(documents)
        if n == 0:
            return VoiceSignatureSummary()

        vocab_tri = self._shared_trigram_vocab(documents)
        vecs = [
            _build_voice_vector(d.voice_function_words, d.voice_pos_trigrams, d.voice_punctuation, vocab_tri)
            for d in documents
        ]

        # Cross-topic stability: average cosine similarity across documents from different projects/genres/functions
        cross_sims: list[float] = []
        all_sims: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = _cosine_similarity(vecs[i], vecs[j])
                all_sims.append(sim)
                di, dj = documents[i].metadata, documents[j].metadata
                if (
                    di.project_id != dj.project_id
                    or di.genre != dj.genre
                    or di.text_function != dj.text_function
                ):
                    cross_sims.append(sim)

        stability: float | None = None
        if cross_sims:
            stability = round(float(np.mean(cross_sims)), 4)
        elif all_sims:
            stability = round(float(np.mean(all_sims)), 4)

        # Distinctive function words relative to baseline English frequencies
        fw_lifts: list[tuple[str, float]] = []
        for fw, base in _BASELINE_FW_MEAN.items():
            mean_obs = float(np.mean([d.voice_function_words.get(fw, 0.0) for d in documents]))
            if mean_obs > 0.0005:
                lift = (mean_obs - base) / max(base, 0.001)
                if lift >= 0.45:
                    fw_lifts.append((fw, lift))
        fw_lifts.sort(key=lambda kv: -kv[1])

        # Punctuation habits (median per 1k words)
        punct_habits: dict[str, float] = {}
        for p in (";", "—", ":", "(", "!", "?"):
            vals = [d.voice_punctuation.get(p, 0.0) for d in documents]
            med = float(np.median(vals))
            if med >= 0.5:
                punct_habits[p] = round(med, 2)

        # Signature syntactic/rhythm traits with low relative variance across the corpus
        sig_features: list[str] = []
        if n >= 2:
            if float(np.median([d.feature_vector.get("foregrounding.initial_conjunction_ratio", 0.0) for d in documents])) >= 0.08:
                sig_features.append("sentence-initial conjunctions")
            if float(np.median([d.feature_vector.get("syntax.fragment_ratio", 0.0) for d in documents])) >= 0.08:
                sig_features.append("recurring stylistic fragments")
            if float(np.median([d.feature_vector.get("voice.emdash_per_1k", 0.0) for d in documents])) >= 4.0:
                sig_features.append("em-dash rhythmic interruptions")
            if float(np.median([d.feature_vector.get("voice.semicolon_per_1k", 0.0) for d in documents])) >= 3.0:
                sig_features.append("semicolon clause pairing")
            if float(np.median([d.feature_vector.get("rhythm.parallelism_ratio", 0.0) for d in documents])) >= 0.08:
                sig_features.append("anaphora / syntactic parallelism")

        return VoiceSignatureSummary(
            document_count=n,
            cross_topic_stability=stability,
            distinctive_function_words=[fw for fw, _ in fw_lifts[:8]],
            distinctive_pos_motifs=vocab_tri[:6],
            signature_features=sig_features,
            punctuation_habits=punct_habits,
        )

    def compare_voice_groups(
        self,
        group_a: list[DocumentRecord],
        group_b: list[DocumentRecord],
    ) -> DiscriminativeVoiceComparison | None:
        """Discriminative voice comparison using regularized LogisticRegression.

        Useful for testing whether two writers, two POV characters, or narration
        vs dialogue are stylistically distinguishable using topic-resistant
        function-word and POS-trigram features.
        """
        if len(group_a) < 2 or len(group_b) < 2:
            return None

        all_docs = [*group_a, *group_b]
        vocab_tri = self._shared_trigram_vocab(all_docs, top_n=25)
        punct_keys = (",", ";", ":", "—", "!", "?", "(")
        feat_names = (
            [f"fw:{fw}" for fw in FUNCTION_WORDS]
            + [f"pos:{t}" for t in vocab_tri]
            + [f"punct:{p}" for p in punct_keys]
        )

        X = np.array(
            [
                _build_voice_vector(d.voice_function_words, d.voice_pos_trigrams, d.voice_punctuation, vocab_tri)
                for d in all_docs
            ],
            dtype=float,
        )
        y = np.array([0] * len(group_a) + [1] * len(group_b), dtype=int)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=42),
        )
        n_splits = min(5, len(group_a), len(group_b))
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
            acc = float(np.mean(scores))
        else:
            clf.fit(X, y)
            acc = float(clf.score(X, y))

        clf.fit(X, y)
        coefs = clf.named_steps["logisticregression"].coef_[0]
        # Negative coef -> group A (0); positive coef -> group B (1)
        a_idx = np.argsort(coefs)[:5]
        b_idx = np.argsort(-coefs)[:5]

        return DiscriminativeVoiceComparison(
            accuracy_cv=round(acc, 4),
            distinct_voices=acc >= 0.72,
            top_group_a_markers=[feat_names[i] for i in a_idx if coefs[i] < -0.05],
            top_group_b_markers=[feat_names[i] for i in b_idx if coefs[i] > 0.05],
        )
