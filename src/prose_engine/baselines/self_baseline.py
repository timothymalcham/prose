"""Self-baseline: compares the writer's current text against their own corpus.

Uses robust non-parametric statistics (median, IQR/MAD, percentile rank) and
prefers context-stratified baselines (e.g., comparing an action scene against
past action scenes) when enough samples exist.
"""

from __future__ import annotations

import numpy as np

from prose_engine.models.document import DocumentMetadata
from prose_engine.models.metrics import DimensionSnapshot
from prose_engine.models.profile import DocumentRecord
from prose_engine.models.report import SelfBaselineDelta

TRACKED_SELF_FEATURES: tuple[str, ...] = (
    "syntax.median_sentence_length",
    "syntax.mean_dependency_distance",
    "syntax.complex_np_ratio",
    "syntax.embedded_heavy_ratio",
    "syntax.fragment_ratio",
    "syntax.passive_voice_ratio",
    "lexical.mattr",
    "lexical.rare_word_ratio",
    "lexical.local_repetition_rate",
    "cohesion.adjacent_overlap",
    "cohesion.ambiguous_pronoun_rate",
    "discourse.explicit_transition_ratio",
    "rhythm.sentence_length_cv",
    "rhythm.short_sentence_ratio",
    "foregrounding.density",
    "narrative.dialogue_char_ratio",
    "narrative.action_verb_ratio",
    "register.informational_vs_involved",
    "register.nominalization_rate",
)


def evaluate_self_baseline(
    snapshot: DimensionSnapshot,
    history: list[DocumentRecord],
    metadata: DocumentMetadata,
) -> list[SelfBaselineDelta]:
    """Compare current feature vector against the writer's historical corpus."""
    if len(history) < 2:
        return []

    current_fv = snapshot.to_feature_vector()

    # Check if we have >=3 historical documents matching the same text_function
    same_func = [
        doc for doc in history if doc.metadata.text_function == metadata.text_function
    ]
    if len(same_func) >= 3 and metadata.text_function.value != "general":
        reference_docs = same_func
        scope = f"text_function:{metadata.text_function.value}"
    else:
        reference_docs = history
        scope = "global"

    deltas: list[SelfBaselineDelta] = []
    for feat in TRACKED_SELF_FEATURES:
        if feat not in current_fv:
            continue
        vals = [d.feature_vector[feat] for d in reference_docs if feat in d.feature_vector]
        if len(vals) < 2:
            continue

        arr = np.array(vals, dtype=float)
        cur = float(current_fv[feat])
        med = float(np.median(arr))
        q25, q75 = np.percentile(arr, [25, 75])
        iqr = float(q75 - q25)
        mad = float(np.median(np.abs(arr - med)))

        # Robust scale with safe floor to avoid division by zero on constant features
        scale = max(1.4826 * mad, iqr / 1.349, float(np.std(arr)), 1e-4)
        robust_z = (cur - med) / scale
        pct = float(np.mean(arr <= cur)) * 100.0

        abs_z = abs(robust_z)
        if abs_z >= 2.2:
            status = "notable_departure"
        elif robust_z >= 1.25:
            status = "elevated"
        elif robust_z <= -1.25:
            status = "lowered"
        else:
            status = "within_typical"

        deltas.append(
            SelfBaselineDelta(
                feature_key=feat,
                current_value=round(cur, 4),
                writer_median=round(med, 4),
                writer_iqr=round(iqr, 4),
                robust_z=round(robust_z, 3),
                percentile=round(pct, 1),
                context_scope=scope,
                status=status,
            )
        )

    return deltas
