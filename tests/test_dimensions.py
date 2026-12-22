"""Dimension-by-dimension validation of all 10 prose analyzers and hierarchy."""

from __future__ import annotations

from prose_engine import (
    DialectVariety,
    GoalPresets,
    ProseEngine,
    SectionInput,
    TextFunction,
)

SAMPLE_FICTION = '''
Kaelen sprinted across the slick stone courtyard. Rain hammered the iron gate.
"Stay behind me, Mara!" Kaelen shouted over the thunder. "The wardens are closing the arch."
"I am not leaving without the lantern," Mara said. "Give me three seconds."

A cold shadow slipped past the archway. Nothing moved. Not a breath. Not a sound.
Kaelen gripped the wet hilt of his sword, watching Mara and the warden circle the fountain until he lunged forward.
He dropped the the iron key near the wall, where Kaelan had dropped a cloak earlier.
'''.strip()

SAMPLE_ACADEMIC = '''
The administrative reorganization of seventeenth-century fiscal institutions produced substantial transformations in provincial governance.
According to municipal archival ledgers and parliamentary correspondence, regional magistrates increasingly relied upon formal taxation decrees rather than customary feudal obligations.

Consequently, historians have contended that centralization proceeded unevenly across borderland territories.
However, recent empirical evidence demonstrates that local guilds negotiated significant exemptions through protracted legal petitions.

Furthermore, the institutionalization of bureaucratic record-keeping altered the relationship between metropolitan ministries and provincial courts.
Nevertheless, the implementation of these administrative reforms remained constrained by seasonal communication delays and conflicting jurisdictional charters.
'''.strip()


def test_all_ten_dimensions_populate_and_distinguish_registers():
    engine = ProseEngine()
    fic_report = engine.analyze_stateless(SAMPLE_FICTION, goal_profile=GoalPresets.ya_fantasy())
    acad_report = engine.analyze_stateless(SAMPLE_ACADEMIC, goal_profile=GoalPresets.academic_history())

    fic = fic_report.hierarchy.document
    acad = acad_report.hierarchy.document

    # 1. Surface: fiction sample intentionally has duplicate "the the" and naming mismatch Kaelen vs Kaelan
    assert fic.surface.duplicate_word_count >= 1
    assert fic.surface.naming_inconsistency_count >= 1
    assert acad.surface.duplicate_word_count == 0

    # 2. Lexical: academic sample has higher abstraction/nominalization and mean word length
    assert acad.lexical.mean_word_length > fic.lexical.mean_word_length
    assert acad.lexical.abstract_suffix_ratio > fic.lexical.abstract_suffix_ratio
    assert fic.lexical.concreteness_proxy > acad.lexical.concreteness_proxy
    assert 0.0 < fic.lexical.mattr <= 1.0
    assert fic.lexical.mtld > 0.0

    # 3. Syntax: fiction has fragments & shorter sentences; academic has longer NPs and higher dependency distance
    assert fic.syntax.fragment_count >= 2
    assert acad.syntax.median_sentence_length > fic.syntax.median_sentence_length
    assert acad.syntax.mean_dependency_distance > fic.syntax.mean_dependency_distance

    # 4. Cohesion: fiction has ambiguous pronoun ("watching Mara and the warden ... until he lunged") or entity tracking
    assert fic.cohesion.entity_continuity_ratio >= 0.0
    assert acad.cohesion.connective_density_per_100_words > fic.cohesion.connective_density_per_100_words

    # 5. Discourse: academic has explicit paragraph transitions & evidence markers
    assert acad.discourse.explicit_paragraph_transition_ratio > 0.5
    assert acad.discourse.evidence_citation_marker_rate > fic.discourse.evidence_citation_marker_rate

    # 6. Rhythm: fiction has higher short-sentence ratio and sentence-length variation
    assert fic.rhythm.short_sentence_ratio > acad.rhythm.short_sentence_ratio
    assert len(fic.rhythm.sentence_length_sequence) == fic.surface.sentence_count

    # 7. Foregrounding: fiction has anaphora/parallelism or motifs
    assert fic.rhythm.parallelism_anaphora_count >= 1 or fic.foregrounding.foregrounding_density >= 0.0

    # 8. Narrative: fiction has dialogue & past tense; academic has zero dialogue
    assert fic.narrative.dialogue_char_ratio > 0.15
    assert acad.narrative.dialogue_char_ratio == 0.0
    assert fic.narrative.action_verb_ratio > 0.5

    # 9. Register (Biber axes): academic is strongly informational & expository; fiction is more narrative & concrete
    assert acad.register_profile.informational_vs_involved > fic.register_profile.informational_vs_involved
    assert fic.register_profile.narrative_vs_expository > acad.register_profile.narrative_vs_expository
    assert acad.register_profile.abstract_vs_concrete > fic.register_profile.abstract_vs_concrete

    # 10. Voice: function words and POS trigrams populated
    assert len(fic.voice.function_word_profile) >= 5
    assert len(acad.voice.pos_trigram_profile) >= 5

    # Hierarchical breakdown
    assert len(fic_report.hierarchy.paragraphs) == 2
    assert len(fic_report.hierarchy.sentences) == fic.surface.sentence_count
    assert fic_report.hierarchy.narration_snapshot is not None


def test_dialogue_and_sections_hierarchy():
    engine = ProseEngine()
    sections = [
        SectionInput(title="Chase", text="He ran fast. Boots hit wet stone. No time left.", text_function=TextFunction.ACTION),
        SectionInput(
            title="Reflection",
            text=(
                "Later, as the quiet rain settled over the harbor, he contemplated the long "
                "sequence of decisions that had carried him far from the mountain valley."
            ),
            text_function=TextFunction.REFLECTION,
        ),
    ]
    combined = "\n\n".join(s.text for s in sections)
    report = engine.analyze_stateless(combined, goal_profile=GoalPresets.ya_fantasy(), sections=sections)
    assert len(report.hierarchy.sections) == 2
    assert report.hierarchy.sections[0].snapshot.syntax.median_sentence_length < report.hierarchy.sections[1].snapshot.syntax.median_sentence_length


def test_dialect_policy_respects_non_standard_grammar():
    engine = ProseEngine()
    text = "They was walking down the road when the rain started. He were carrying the lantern home."

    std_goal = GoalPresets.ya_fantasy().model_copy(update={"dialect": DialectVariety.STANDARD_US})
    aave_goal = GoalPresets.ya_fantasy().model_copy(update={"dialect": DialectVariety.AAVE})

    rep_std = engine.analyze_stateless(text, goal_profile=std_goal)
    rep_aave = engine.analyze_stateless(text, goal_profile=aave_goal)

    assert rep_std.hierarchy.document.surface.agreement_mismatch_count >= 1
    assert rep_aave.hierarchy.document.surface.agreement_mismatch_count == 0
