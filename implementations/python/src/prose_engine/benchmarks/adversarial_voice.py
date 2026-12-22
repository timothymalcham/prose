"""Benchmark 5: Adversarial confound tests & longitudinal trajectory recovery.

Directly implements the adversarial validation tests prescribed in
deep-research-report.md:
  1. Topic-swap authorship test: 3 distinct stylistic voices each writing across
     4 unrelated topics (fantasy, marine biology, urban transit, botany). Verifies
     that topic-resistant voice vectors separate AUTHOR identity far better than
     TOPIC identity (Author ROC-AUC >> Topic-Confound ROC-AUC).
  2. Dialogue vs. Narration isolation invariance: injecting stylized dialogue into
     a narration passage leaves narration_snapshot syntax/register closely anchored.
  3. Longitudinal change-point & trajectory recovery: verifies accurate recovery of
     STABLE_SIGNATURE, CONTROLLED_RANGE, RECENT_EXPERIMENT (with change-point),
     and POSSIBLE_REGRESSION.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import numpy as np
from sklearn.metrics import roc_auc_score

from prose_engine.analyzers.runner import analyze_snapshot, run_hierarchical_analysis
from prose_engine.benchmarks.loaders import AuthorshipItem
from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.engine import ProseEngine
from prose_engine.ml.voice_model import _build_voice_vector, _cosine_similarity
from prose_engine.models.document import DocumentMetadata
from prose_engine.models.evidence import FeatureTrajectoryLabel
from prose_engine.models.goals import GoalPresets, TextFunction
from prose_engine.nlp.pipeline import parse_document

# 3 distinct stylistic voices x 4 completely different topics = 12 passages
BUILTIN_TOPIC_SWAP_CORPUS: tuple[AuthorshipItem, ...] = (
    # Author A: paratactic, sentence-initial conjunctions ("And", "But", "Still"), em-dashes, semicolons
    AuthorshipItem(
        "a_fantasy",
        "author_a",
        "fantasy",
        "And the iron gate groaned—rust biting stone—yet nobody stepped forward. But the torches kept guttering in the wind. Still we watched; still the tower held its breath. And then the bell cracked open, and ash drifted over the parapet.",
    ),
    AuthorshipItem(
        "a_marine",
        "author_a",
        "marine_biology",
        "And the kelp forest swayed—cold current pulling—yet the reef stayed quiet. But the tide kept rising against the shelf. Still we drifted; still the hull creaked softly. And then the sonar pinged once, and silt curled above the trench.",
    ),
    AuthorshipItem(
        "a_transit",
        "author_a",
        "urban_transit",
        "And the commuter train stalled—steel screeching on wet rails—yet nobody complained aloud. But the signal lamps stayed red down the tunnel. Still we waited; still the platform hummed overhead. And then the brakes released, and sparks leaped along the third rail.",
    ),
    AuthorshipItem(
        "a_botany",
        "author_a",
        "botany",
        "And the cedar boughs bent—heavy frost gripping pine needles—yet nothing snapped. But the greenhouse glass steamed over anyway. Still we pruned; still the damp soil smelled sharp. And then the vents clicked open, and mist rolled across the benches.",
    ),
    # Author B: formal academic nominalization, passive voice, discourse connectives ("Consequently", "Nevertheless", "Furthermore")
    AuthorshipItem(
        "b_fantasy",
        "author_b",
        "fantasy",
        "The fortification of northern citadels was characterized by systematic masonry reinforcement and centralized garrison provisioning. Consequently, defensive resilience was maintained throughout prolonged winter blockades. Nevertheless, provincial governors frequently contested these statutory obligations.",
    ),
    AuthorshipItem(
        "b_marine",
        "author_b",
        "marine_biology",
        "The stratification of pelagic thermal layers is governed by seasonal wind circulation and salinity gradients. Consequently, nutrient distribution across continental shelves exhibits measurable vertical variation. Nevertheless, resilient reef assemblages occasionally demonstrate localized physiological adaptation.",
    ),
    AuthorshipItem(
        "b_transit",
        "author_b",
        "urban_transit",
        "The modernization of metropolitan rail corridors was constrained by fragmented municipal jurisdictions and legacy signaling infrastructure. Consequently, scheduling reliability declined during peak commuter intervals. Nevertheless, targeted substation upgrades substantially improved operational throughput.",
    ),
    AuthorshipItem(
        "b_botany",
        "author_b",
        "botany",
        "The germination of alpine perennial species is regulated by prolonged vernalization and photoperiod sensitivity. Consequently, premature snowmelt disrupts synchronized pollination cycles across elevated meadows. Nevertheless, genetically diverse populations frequently preserve viable seed reserves.",
    ),
    # Author C: intimate 1st-person reflective with parentheticals, hedging ("perhaps", "almost"), questions
    AuthorshipItem(
        "c_fantasy",
        "author_c",
        "fantasy",
        "I kept wondering (perhaps foolishly, given how late it had grown) whether our scouts would ever return through the eastern fog. Maybe I should have stayed near the hearth? Almost every watchman I knew seemed tired, though I could not quite blame them.",
    ),
    AuthorshipItem(
        "c_marine",
        "author_c",
        "marine_biology",
        "I kept wondering (perhaps naively, given how murky the bay looked) whether our divers would actually spot the migrating rays before dusk. Maybe I should have checked the charts again? Almost every biologist I knew seemed hopeful, though I could not quite share their certainty.",
    ),
    AuthorshipItem(
        "c_transit",
        "author_c",
        "urban_transit",
        "I kept wondering (perhaps impatiently, given how crowded the concourse felt) whether our express line would finally clear the junction before seven. Maybe I should have walked across the river instead? Almost every rider I watched seemed resigned, though I could not quite settle down.",
    ),
    AuthorshipItem(
        "c_botany",
        "author_c",
        "botany",
        "I kept wondering (perhaps stubbornly, given how dry the spring remained) whether our heirloom saplings would survive another week without rain. Maybe I should have mulched the lower beds earlier? Almost every grower I asked seemed cautious, though I could not quite give up on the orchard.",
    ),
)

_PURE_NARRATION = (
    "Elena walked carefully along the wet limestone embankment, examining the rusted mooring rings "
    "embedded in the wall while distant harbor bells marked the change of watch. "
    "The mist thickened around the stone pilings, softening every lantern reflection into a pale blur."
)

_STYLIZED_DIALOGUE_ADDITION = (
    ' "Hey! Stop! Don\'t move—seriously, not an inch!" Marcus barked. '
    '"Wait... what?! You\'re joking! No way! Not tonight!" Mara yelled back. '
    '"Run! Now! Grab the rope—fast!"'
)


def run_adversarial_voice_benchmark(
    spacy_model: str = "en_core_web_sm",
    authorship_items: list[AuthorshipItem] | tuple[AuthorshipItem, ...] = BUILTIN_TOPIC_SWAP_CORPUS,
) -> BenchmarkResult:
    t0 = time.perf_counter()
    diagnostics: list[CaseDiagnostic] = []

    # ------------------------------------------------------------------
    # Part 1: Cross-topic authorship verification vs. topic-confound AUC
    # ------------------------------------------------------------------
    snapshots = []
    trigram_totals: dict[str, float] = {}
    for item in authorship_items:
        parsed = parse_document(item.text, model_name=spacy_model)
        snap = analyze_snapshot(parsed)
        snapshots.append((item, snap))
        for tri, val in snap.voice.pos_trigram_profile.items():
            trigram_totals[tri] = trigram_totals.get(tri, 0.0) + val

    vocab_tri = [k for k, _ in sorted(trigram_totals.items(), key=lambda kv: -kv[1])[:30]]
    vecs = [
        _build_voice_vector(
            snap.voice.function_word_profile,
            snap.voice.pos_trigram_profile,
            snap.voice.punctuation_profile,
            vocab_tri,
        )
        for _, snap in snapshots
    ]

    # Standardize across corpus for Cosine Burrows' Delta
    mat = np.array(vecs, dtype=float)
    mean = np.mean(mat, axis=0)
    std = np.std(mat, axis=0)
    active = std > 1e-6
    z_mat = (mat[:, active] - mean[active]) / std[active]

    same_author_labels: list[int] = []
    same_topic_labels: list[int] = []
    pair_sims: list[float] = []
    cross_topic_same_author_sims: list[float] = []
    same_topic_diff_author_sims: list[float] = []

    n = len(snapshots)
    for i in range(n):
        for j in range(i + 1, n):
            item_i, _ = snapshots[i]
            item_j, _ = snapshots[j]
            sim = _cosine_similarity(z_mat[i], z_mat[j])
            same_auth = item_i.author == item_j.author
            same_top = item_i.topic == item_j.topic
            same_author_labels.append(1 if same_auth else 0)
            same_topic_labels.append(1 if same_top else 0)
            pair_sims.append(sim)
            if same_auth and not same_top:
                cross_topic_same_author_sims.append(sim)
            elif same_top and not same_auth:
                same_topic_diff_author_sims.append(sim)

    author_auc = float(roc_auc_score(same_author_labels, pair_sims))
    topic_confound_auc = (
        float(roc_auc_score(same_topic_labels, pair_sims))
        if len(set(same_topic_labels)) > 1
        else 0.5
    )
    mean_same_auth_diff_topic = float(np.mean(cross_topic_same_author_sims)) if cross_topic_same_author_sims else 0.0
    mean_diff_auth_same_topic = float(np.mean(same_topic_diff_author_sims)) if same_topic_diff_author_sims else 0.0
    voice_over_topic_margin = mean_same_auth_diff_topic - mean_diff_auth_same_topic

    diagnostics.append(
        CaseDiagnostic(
            case_id="topic_swap_voice_vs_topic",
            passed=author_auc >= 0.85 and voice_over_topic_margin > 0.25,
            expected={"author_auc": ">=0.85", "voice_over_topic_margin": ">0.25"},
            observed={
                "author_auc": round(author_auc, 4),
                "topic_confound_auc": round(topic_confound_auc, 4),
                "mean_same_author_diff_topic": round(mean_same_auth_diff_topic, 4),
                "mean_diff_author_same_topic": round(mean_diff_auth_same_topic, 4),
            },
            detail="Voice vectors must cluster by author across swapped topics rather than by topic.",
        )
    )

    # ------------------------------------------------------------------
    # Part 2: Dialogue vs. Narration isolation invariance
    # ------------------------------------------------------------------
    _, pure_hier = run_hierarchical_analysis(_PURE_NARRATION, spacy_model=spacy_model)
    _, mixed_hier = run_hierarchical_analysis(
        _PURE_NARRATION + _STYLIZED_DIALOGUE_ADDITION,
        spacy_model=spacy_model,
    )
    pure_mdd = pure_hier.document.syntax.mean_dependency_distance
    mixed_full_mdd = mixed_hier.document.syntax.mean_dependency_distance
    isolated_narr_mdd = (
        mixed_hier.narration_snapshot.syntax.mean_dependency_distance
        if mixed_hier.narration_snapshot is not None
        else mixed_full_mdd
    )
    narr_drift = abs(isolated_narr_mdd - pure_mdd)
    full_drift = abs(mixed_full_mdd - pure_mdd)
    isolation_preserved = narr_drift < full_drift and narr_drift <= 0.6

    diagnostics.append(
        CaseDiagnostic(
            case_id="dialogue_narration_isolation",
            passed=isolation_preserved,
            expected={"narration_mdd_drift": "<=0.6 and < full_drift"},
            observed={
                "pure_mdd": pure_mdd,
                "mixed_full_mdd": mixed_full_mdd,
                "isolated_narration_mdd": isolated_narr_mdd,
                "narr_drift": round(narr_drift, 3),
                "full_drift": round(full_drift, 3),
            },
            detail="Narration snapshot should resist distortion from heavily fragmented dialogue.",
        )
    )

    # ------------------------------------------------------------------
    # Part 3: Longitudinal change-point & trajectory recovery
    # ------------------------------------------------------------------
    engine = ProseEngine(spacy_model=spacy_model)
    engine.create_writer("bench_long", goal_profile=GoalPresets.ya_fantasy())
    t_base = datetime(2026, 1, 1, tzinfo=UTC)

    short_action = "He sprinted across the slick deck. Rain bit his face. Steel clashed. No escape."
    long_reflect = (
        "Standing quietly beneath the vaulted colonnade after the crowd departed, she reflected upon "
        "the intricate sequence of compromises that had gradually reshaped their coastal alliance over two decades."
    )
    # 6 docs: alternating action/reflection -> controlled range; then 3 docs with sudden surface typo spike -> regression
    for i in range(3):
        engine.analyze(
            "bench_long",
            short_action,
            metadata=DocumentMetadata(text_function=TextFunction.ACTION, timestamp=t_base + timedelta(days=i * 2)),
        )
        engine.analyze(
            "bench_long",
            long_reflect,
            metadata=DocumentMetadata(text_function=TextFunction.REFLECTION, timestamp=t_base + timedelta(days=i * 2 + 1)),
        )
    for i in range(3):
        sloppy = (
            "Elena crossed the the narrow bridge and dropped the the brass lantern. "
            "Cold water rushed below ,, splashing the the damp timber beams."
        )
        engine.analyze(
            "bench_long",
            sloppy,
            metadata=DocumentMetadata(text_function=TextFunction.GENERAL, timestamp=t_base + timedelta(days=10 + i)),
        )

    prof = engine.get_profile("bench_long")
    assert prof is not None
    sl_evo = prof.feature_evolutions["syntax.median_sentence_length"]
    surf_evo = prof.feature_evolutions["surface.flags_per_1k"]

    controlled_ok = sl_evo.trajectory_label == FeatureTrajectoryLabel.CONTROLLED_RANGE
    regression_ok = surf_evo.trajectory_label == FeatureTrajectoryLabel.POSSIBLE_REGRESSION
    # Change point expected around index 6 (allow +/- 1)
    cp_ok = any(5 <= cp <= 7 for cp in surf_evo.change_point_indices)
    longitudinal_score = (int(controlled_ok) + int(regression_ok) + int(cp_ok)) / 3.0

    diagnostics.append(
        CaseDiagnostic(
            case_id="longitudinal_trajectory_recovery",
            passed=longitudinal_score == 1.0,
            expected={"controlled_range": True, "possible_regression": True, "change_point_near_6": True},
            observed={
                "sentence_length_label": sl_evo.trajectory_label.value,
                "surface_flags_label": surf_evo.trajectory_label.value,
                "surface_change_points": surf_evo.change_point_indices,
            },
            detail="Controlled modulation, regression detection, and change-point localization.",
        )
    )

    checks = [
        make_check("cross_topic_author_auc", author_auc, threshold=0.85, comparator=">=", note="Same-author across swapped topics"),
        make_check("topic_confound_auc", topic_confound_auc, threshold=0.65, comparator="<=", note="Lower means less topic leakage"),
        make_check("voice_over_topic_margin", voice_over_topic_margin, threshold=0.25, comparator=">="),
        make_check("dialogue_isolation_pass", 1.0 if isolation_preserved else 0.0, threshold=1.0, comparator=">="),
        make_check("longitudinal_recovery_rate", longitudinal_score, threshold=1.0, comparator=">="),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="adversarial_voice_and_longitudinal",
        dimension="voice+longitudinal",
        description="Adversarial topic-swap authorship confounding, dialogue/narration isolation, and longitudinal change-point recovery.",
        sample_count=len(authorship_items) + 11,
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "author_auc": round(author_auc, 4),
            "topic_confound_auc": round(topic_confound_auc, 4),
            "voice_over_topic_margin": round(voice_over_topic_margin, 4),
            "narration_mdd_drift": round(narr_drift, 4),
            "full_mdd_drift": round(full_drift, 4),
            "surface_change_points": surf_evo.change_point_indices,
        },
        diagnostics=diagnostics,
    )
