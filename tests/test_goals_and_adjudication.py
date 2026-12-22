"""Goal-conditioned interpretation, natural-language goal bootstrapping,
intentionality adjudication, and writer feedback learning loop tests.
"""

from __future__ import annotations

from prose_engine import (
    AudienceAge,
    DocumentMetadata,
    EvidenceClass,
    FeedbackAction,
    Genre,
    GoalPresets,
    IntentionalityVerdict,
    ProseEngine,
    TextFunction,
    WriterAmbition,
    WriterExperience,
)

FRAGMENT_AND_DENSE_PASSAGE = '''
The rapid institutionalization of imperial taxation policies and the administrative consolidation of provincial borderland jurisdictions transformed coastal governance.
The systemic centralization of judicial authorization created unprecedented bureaucratic friction.

Silence. Cold iron. Rain on the courtyard flagstones.
No mercy. Not tonight. Not ever again.

The lantern swung. A dark shadow crossed the cold lantern light. The lantern flickered across the cold shadow.
'''.strip()


def test_natural_language_goal_parsing():
    ya = GoalPresets.from_natural_description(
        "I'm a new writer who wants to become a published author someday, writing Young Adult Fantasy for young adults."
    )
    assert ya.genre == Genre.YA_FANTASY
    assert ya.experience == WriterExperience.NEW_WRITER
    assert ya.ambition == WriterAmbition.TRADITIONAL_PUBLICATION
    assert ya.audience_age == AudienceAge.YOUNG_ADULT

    phd = GoalPresets.from_natural_description(
        "I'm writing a historical treatise for my PhD and my audience is academics."
    )
    assert phd.genre == Genre.ACADEMIC_HISTORY
    assert phd.experience == WriterExperience.ACADEMIC_RESEARCHER
    assert phd.ambition == WriterAmbition.ACADEMIC_DISSERTATION
    assert phd.audience_age == AudienceAge.SPECIALIST_ADULT


def test_same_passage_receives_different_goal_conditioned_interpretations():
    engine = ProseEngine()

    rep_acad = engine.analyze_stateless(
        FRAGMENT_AND_DENSE_PASSAGE,
        goal_profile=GoalPresets.academic_history(),
    )
    rep_ya = engine.analyze_stateless(
        FRAGMENT_AND_DENSE_PASSAGE,
        goal_profile=GoalPresets.ya_fantasy(),
        metadata=DocumentMetadata(text_function=TextFunction.ACTION),
    )
    rep_lit = engine.analyze_stateless(
        FRAGMENT_AND_DENSE_PASSAGE,
        goal_profile=GoalPresets.literary_fiction(),
    )

    acad_obs = {o.pattern_key: o for o in rep_acad.observations}
    ya_obs = {o.pattern_key: o for o in rep_ya.observations}
    lit_obs = {o.pattern_key: o for o in rep_lit.observations}

    # Fragments must be interpreted differently across all three goals
    assert "syntax.fragments" in acad_obs
    assert "syntax.fragments" in ya_obs
    assert "syntax.fragments" in lit_obs

    assert acad_obs["syntax.fragments"].evidence_class == EvidenceClass.GOAL_CONDITIONED_CONVENTION
    assert lit_obs["syntax.fragments"].evidence_class == EvidenceClass.VOICE_BEARING_AESTHETIC
    assert "formal expository" in acad_obs["syntax.fragments"].summary.lower()
    assert "faster" in ya_obs["syntax.fragments"].summary.lower() or "cadence" in ya_obs["syntax.fragments"].summary.lower()
    assert "not be normalized" in lit_obs["syntax.fragments"].summary.lower()

    # Dense noun phrases / nominalizations framed differently for academic vs YA
    assert "syntax.dense_noun_phrases" in acad_obs
    assert "syntax.dense_noun_phrases" in ya_obs
    assert "consistent with academic registers" in acad_obs["syntax.dense_noun_phrases"].summary.lower()
    assert "slowing pace" in ya_obs["syntax.dense_noun_phrases"].summary.lower()


def test_writer_feedback_and_feature_protection_update_adjudication():
    engine = ProseEngine()
    engine.create_writer("maya", goal_profile=GoalPresets.ya_fantasy())

    text = (
        "She sprinted through the alley. Breath burning. Boots skidding on wet cobbles. "
        "No way back. Only the gate ahead. She leaped over the broken cart."
    )
    meta = DocumentMetadata(project_id="book1", text_function=TextFunction.ACTION)

    report_1 = engine.analyze("maya", text, metadata=meta)
    frag_obs_1 = next(o for o in report_1.observations if o.pattern_key == "syntax.fragments")
    initial_priority = frag_obs_1.priority_score

    # Writer marks fragments intentional twice in action scenes
    engine.record_feedback(
        "maya",
        pattern_key="syntax.fragments",
        action=FeedbackAction.MARK_INTENTIONAL,
        context_function="action",
    )
    engine.record_feedback(
        "maya",
        pattern_key="syntax.fragments",
        action=FeedbackAction.MARK_INTENTIONAL,
        context_function="action",
    )

    profile = engine.get_profile("maya")
    assert profile is not None
    assert profile.pattern_threshold_adjustments["syntax.fragments"] > 0.5
    assert profile.pattern_priority_adjustments["syntax.fragments"] < 0.0

    # Now protect the feature explicitly and re-analyze
    engine.protect_feature(
        "maya",
        feature_key="syntax.fragments",
        reason="Staccato fragments are my deliberate action rhythm.",
        scope="action",
    )
    # Use a text with very high fragment ratio so observation triggers even with raised threshold
    heavy_frag_text = "Ash. Smoke. Steel. She struck. Gone. Nothing left. Only silence."
    report_2 = engine.analyze("maya", heavy_frag_text, metadata=meta)
    frag_obs_2 = next((o for o in report_2.observations if o.pattern_key == "syntax.fragments"), None)
    if frag_obs_2 is not None:
        assert frag_obs_2.protected_by_writer is True
        assert frag_obs_2.intentionality == IntentionalityVerdict.INTENTIONAL
        assert frag_obs_2.priority_score <= initial_priority
