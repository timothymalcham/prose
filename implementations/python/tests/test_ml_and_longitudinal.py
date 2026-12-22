"""Longitudinal learning, ML clustering, anomaly detection, and adversarial
confound tests (cross-topic voice stability & discriminative voice comparison).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from prose_engine import (
    DocumentMetadata,
    FeatureTrajectoryLabel,
    GoalPresets,
    ProseEngine,
    TextFunction,
)

ACTION_DRAFTS = [
    (
        "Kaelen vaulted the parapet. Rain lashed his face. Steel rang behind him. "
        "\"Move!\" Mara yelled. \"The bridge is falling!\" "
        "He sprinted across the slick timbers. Arrows hissed past his ear. No time to look back."
    ),
    (
        "Mara kicked the cellar door open. Smoke poured into the stairwell. Footsteps pounded above. "
        "\"Take the left tunnel!\" Kaelen shouted. \"I will hold the stairs!\" "
        "She grabbed the lantern and ran. Dust fell from the beams. Another crash shook the stone."
    ),
    (
        "The hound lunged through the thorn hedge. Kaelen ducked beneath its jaws. His blade caught the iron collar. "
        "\"Now, Mara!\" he barked. "
        "She loosed a single bolt. The beast skidded in the mud and bolted into the fog."
    ),
    (
        "Torches flared along the harbor wall. Mara cut the mooring rope with one sharp stroke. "
        "\"Jump!\" Kaelen called from the skiff. "
        "She leaped across the dark water and hit the wet planks hard. Oars bit the tide."
    ),
]

REFLECTIVE_DRAFTS = [
    (
        "For hours afterward, Kaelen sat beside the narrow casement window, listening to the slow rhythm "
        "of winter rain along the slate eaves while he wondered whether any oath made in fear could survive "
        "the quieter seasons of peace. The harbor below looked deceptively calm beneath a silver veil of mist, "
        "and every distant bell reminded him of the villages they had left behind without proper farewells."
    ),
    (
        "In the quiet library above the cloister, Mara traced the faded ink of the coastal charts, noticing how "
        "generations of mapmakers had redrawn the shoreline whenever storms reshaped the shoals. Memory worked "
        "in much the same fashion, softening sharp ledges into gentle curves until even old betrayals began to "
        "resemble inevitable turns of weather rather than deliberate human choices."
    ),
    (
        "Long after the hearth embers settled into pale ash, she remained awake at the cedar table, weighing "
        "what it meant to inherit a crown that nobody in the eastern provinces still recognized as legitimate. "
        "Every ledger in the vault documented a different grievance, and none of the chroniclers agreed on who "
        "had fired the first granary during the autumn drought."
    ),
    (
        "Morning arrived slowly across the terraced hills, revealing thin ribbons of woodsmoke rising from cottages "
        "that had somehow endured three successive sieges without abandoning their orchards. Watching the farmers "
        "prune the frost-blackened branches, Kaelen realized that endurance was rarely dramatic; it consisted instead "
        "of stubborn, ordinary labor repeated long after the banners disappeared."
    ),
]

ACADEMIC_OUTLIER = (
    "The institutionalization of early modern maritime jurisprudence necessitated the systematic codification "
    "of jurisdictional boundaries across competing mercantile confederations. According to archival treatises "
    "and diplomatic correspondence, administrative centralization encountered persistent structural resistance "
    "from autonomous guild assemblies. Furthermore, historiographical scholarship demonstrates that fiscal "
    "standardization depended upon bureaucratic enforcement mechanisms rather than ceremonial sovereignty."
)


def test_longitudinal_modes_and_outlier_detection():
    engine = ProseEngine()
    engine.create_writer(
        "devon",
        goal_profile="I'm a new writer writing YA fantasy aiming for traditional publication.",
    )

    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    # Interleave 4 action scenes and 4 reflective scenes
    for i in range(4):
        engine.analyze(
            "devon",
            ACTION_DRAFTS[i],
            metadata=DocumentMetadata(
                project_id="crown-of-ash",
                title=f"Action {i + 1}",
                text_function=TextFunction.ACTION,
                timestamp=base_time + timedelta(days=i * 2),
            ),
        )
        engine.analyze(
            "devon",
            REFLECTIVE_DRAFTS[i],
            metadata=DocumentMetadata(
                project_id="crown-of-ash",
                title=f"Reflection {i + 1}",
                text_function=TextFunction.REFLECTION,
                timestamp=base_time + timedelta(days=i * 2 + 1),
            ),
        )

    understanding = engine.get_writer_understanding("devon")
    assert understanding.document_count == 8
    assert understanding.total_words_analyzed > 300
    # Unsupervised KMeans should discover at least 2 distinct stylistic modes (action vs reflection)
    assert len(understanding.stylistic_modes) >= 2
    # Sentence length / dialogue / rhythm should show controlled range across action vs reflection!
    controlled_keys = {e.feature_key for e in understanding.controlled_ranges}
    assert any(
        k in controlled_keys
        for k in (
            "syntax.median_sentence_length",
            "rhythm.short_sentence_ratio",
            "narrative.dialogue_char_ratio",
            "syntax.mean_dependency_distance",
        )
    )
    assert understanding.narrative_summary != ""

    # Now feed a sudden academic outlier and verify IsolationForest + self-baseline detects departure!
    outlier_report = engine.analyze(
        "devon",
        ACADEMIC_OUTLIER,
        metadata=DocumentMetadata(
            project_id="crown-of-ash",
            title="Sudden Academic Dump",
            text_function=TextFunction.EXPOSITION,
            timestamp=base_time + timedelta(days=20),
        ),
        learn=False,
    )
    assert outlier_report.baselines.anomaly_score is not None
    assert outlier_report.baselines.is_baseline_outlier is True
    assert len(outlier_report.baselines.outlier_contributing_features) >= 1
    assert any(o.pattern_key == "ml.baseline_departure" for o in outlier_report.observations)


def test_longitudinal_change_point_and_regression_detection():
    engine = ProseEngine()
    engine.create_writer("alex", goal_profile=GoalPresets.ya_fantasy())
    base_time = datetime(2026, 2, 1, tzinfo=UTC)

    # First 4 clean chapters, then 3 chapters with repeated typos / duplicate words -> possible regression
    clean = (
        "Elena stepped onto the timber bridge and gripped the rope rail. "
        "Below her, the river churned against black boulders. "
        "She checked the lantern wick before crossing into the pines."
    )
    sloppy = (
        "Elena stepped onto the the timber bridge and gripped the the rope rail. "
        "Below her , the river churned against black boulders ,, splashing her boots. "
        "She checked the the lantern wick before crossing into the the pines."
    )

    for i in range(4):
        engine.analyze(
            "alex",
            clean,
            metadata=DocumentMetadata(
                project_id="novel",
                title=f"Ch {i + 1}",
                timestamp=base_time + timedelta(days=i),
            ),
        )
    for i in range(3):
        engine.analyze(
            "alex",
            sloppy,
            metadata=DocumentMetadata(
                project_id="novel",
                title=f"Ch {i + 5}",
                timestamp=base_time + timedelta(days=i + 4),
            ),
        )

    profile = engine.get_profile("alex")
    assert profile is not None
    surf_evo = profile.feature_evolutions["surface.flags_per_1k"]
    assert surf_evo.trajectory_label == FeatureTrajectoryLabel.POSSIBLE_REGRESSION
    assert len(surf_evo.change_point_indices) >= 1


def test_adversarial_cross_topic_voice_stability_and_discrimination():
    """Adversarial confound test: same stylistic voice across totally different
    topics (medieval fantasy vs marine biology) should stay cohesive, while a
    markedly different voice is discriminatively separated.
    """
    engine = ProseEngine()
    engine.create_writer("voice_test", goal_profile=GoalPresets.literary_fiction())
    base_time = datetime(2026, 3, 1, tzinfo=UTC)

    # Voice A: heavy sentence-initial conjunctions, em-dashes, short punchy cadence across 2 topics
    voice_a_texts = [
        ("fantasy", "And the gate groaned—iron biting stone—yet nobody stepped forward. But the ash kept falling. Still we waited; still the torches guttered."),
        ("fantasy", "And the watchtower leaned—timber groaning—yet the bell never rang. But the river rose anyway. Still they watched; still the road stayed empty."),
        ("marine", "And the kelp swayed—cold current pulling—yet the reef stayed silent. But the tide kept turning. Still the crabs waited; still the shells rattled."),
        ("marine", "And the trench darkened—pressure mounting—yet the lantern held steady. But the sonar pinged again. Still we drifted; still the hull creaked."),
    ]
    # Voice B: formal academic passive/nominal style across the same two topics
    voice_b_texts = [
        ("fantasy", "The fortification of northern citadels was characterized by systematic masonry reinforcement. Consequently, defensive garrisons maintained prolonged resilience during seasonal blockades."),
        ("fantasy", "The administration of royal granaries was organized through centralized taxation charters. Nevertheless, provincial governors frequently contested these statutory distributions."),
        ("marine", "The stratification of pelagic thermal layers is governed by seasonal wind circulation. Consequently, nutrient distribution across coastal shelves exhibits measurable vertical gradients."),
        ("marine", "The calcification of coral skeletons is influenced by oceanic carbonate saturation. Nevertheless, resilient reef assemblages occasionally demonstrate localized physiological adaptation."),
    ]

    for idx, (topic, txt) in enumerate(voice_a_texts):
        engine.analyze(
            "voice_test",
            txt,
            metadata=DocumentMetadata(
                project_id=f"voiceA_{topic}",
                title=f"A_{idx}",
                extra={"voice": "A", "topic": topic},
                timestamp=base_time + timedelta(days=idx),
            ),
        )
    for idx, (topic, txt) in enumerate(voice_b_texts):
        engine.analyze(
            "voice_test",
            txt,
            metadata=DocumentMetadata(
                project_id=f"voiceB_{topic}",
                title=f"B_{idx}",
                extra={"voice": "B", "topic": topic},
                timestamp=base_time + timedelta(days=idx + 10),
            ),
        )

    # Discriminative comparison should separate Voice A vs Voice B even though both span fantasy & marine topics!
    comp = engine.compare_voice_subsets(
        "voice_test",
        filter_a=lambda d: d.metadata.extra.get("voice") == "A",
        filter_b=lambda d: d.metadata.extra.get("voice") == "B",
    )
    assert comp is not None
    assert comp.accuracy_cv >= 0.75
    assert comp.distinct_voices is True
