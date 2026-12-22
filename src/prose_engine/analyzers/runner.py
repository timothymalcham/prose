"""Orchestrates all 10 dimension analyzers across the text hierarchy:
sentence -> paragraph -> section -> document (+ dialogue/narration isolation).
"""

from __future__ import annotations

from prose_engine.analyzers.base import safe_div, sentence_words
from prose_engine.analyzers.cohesion import analyze_cohesion
from prose_engine.analyzers.discourse import analyze_discourse
from prose_engine.analyzers.foregrounding import analyze_foregrounding
from prose_engine.analyzers.lexical import analyze_lexical
from prose_engine.analyzers.narrative import analyze_narrative
from prose_engine.analyzers.register import analyze_register
from prose_engine.analyzers.rhythm import analyze_rhythm
from prose_engine.analyzers.surface import analyze_surface
from prose_engine.analyzers.syntax import (
    SUBORDINATE_DEPS,
    analyze_syntax,
    is_sentence_fragment,
    sentence_dependency_distance,
    sentence_parse_depth,
)
from prose_engine.analyzers.voice import analyze_voice
from prose_engine.models.document import SectionInput
from prose_engine.models.goals import WriterGoalProfile
from prose_engine.models.metrics import (
    DimensionSnapshot,
    HierarchicalAnalysis,
    ParagraphProfile,
    SectionAnalysis,
    SentenceProfile,
)
from prose_engine.nlp.lexicons import NOMINALIZATION_SUFFIXES, PUBLIC_VERBS
from prose_engine.nlp.pipeline import ParsedDocument, parse_document


def analyze_snapshot(
    parsed: ParsedDocument,
    goal: WriterGoalProfile | None = None,
) -> DimensionSnapshot:
    """Run all 10 dimension analyzers on a single ParsedDocument."""
    return DimensionSnapshot(
        surface=analyze_surface(parsed, goal=goal),
        lexical=analyze_lexical(parsed),
        syntax=analyze_syntax(parsed),
        cohesion=analyze_cohesion(parsed),
        discourse=analyze_discourse(parsed),
        rhythm=analyze_rhythm(parsed),
        foregrounding=analyze_foregrounding(parsed),
        narrative=analyze_narrative(parsed),
        register_profile=analyze_register(parsed),
        voice=analyze_voice(parsed),
    )


def _is_bare_speech_tag(segment: str) -> bool:
    words = [w.strip(".,!?;:—-").lower() for w in segment.split() if w.strip(".,!?;:—-")]
    if not words or len(words) > 4:
        return False
    for w in words:
        if (
            w in PUBLIC_VERBS
            or w.removesuffix("ed") in PUBLIC_VERBS
            or w.removesuffix("d") in PUBLIC_VERBS
            or w.removesuffix("s") in PUBLIC_VERBS
        ):
            return True
    return False


def _split_dialogue_and_narration(parsed: ParsedDocument) -> tuple[str, str]:
    """Separate quoted dialogue from narration so voice & syntax can be inspected independently.

    Short bare attribution tags immediately following removed quotes (e.g., 'Marcus barked.')
    are excluded from the narration prose stream so dialogue pacing does not distort narration metrics.
    """
    if not parsed.dialogue_char_ranges:
        return "", parsed.text

    dialogue_parts: list[str] = []
    narration_parts: list[str] = []
    cursor = 0
    for start, end in parsed.dialogue_char_ranges:
        if start > cursor:
            segment = parsed.text[cursor:start].strip()
            if segment and not (cursor > 0 and _is_bare_speech_tag(segment)):
                narration_parts.append(segment)
        # Strip outer quote marks for clean parsing of spoken text
        spoken = parsed.text[start:end].strip(' "“”')
        if spoken:
            dialogue_parts.append(spoken)
        cursor = end
    if cursor < len(parsed.text):
        tail = parsed.text[cursor:].strip()
        if tail and not _is_bare_speech_tag(tail):
            narration_parts.append(tail)

    return "\n".join(dialogue_parts).strip(), " ".join(narration_parts).strip()


def run_hierarchical_analysis(
    text: str,
    goal: WriterGoalProfile | None = None,
    sections: list[SectionInput] | None = None,
    spacy_model: str = "en_core_web_sm",
    isolate_dialogue: bool = True,
) -> tuple[ParsedDocument, HierarchicalAnalysis]:
    """Analyze text hierarchically: sentence, paragraph, optional sections,
    document, and isolated dialogue/narration snapshots when sufficient text exists.
    """
    parsed = parse_document(text, model_name=spacy_model)
    doc_snapshot = analyze_snapshot(parsed, goal=goal)

    # Sentence-level profiles
    sent_profiles: list[SentenceProfile] = []
    for idx, sent in enumerate(parsed.sentences):
        words = sentence_words(sent)
        subs = sum(1 for t in sent if t.dep_ in SUBORDINATE_DEPS)
        coords = sum(1 for t in sent if t.dep_ == "conj" and t.pos_ in {"VERB", "AUX"})
        sent_profiles.append(
            SentenceProfile(
                index=idx,
                paragraph_index=parsed.paragraph_index_for_char(sent.start_char),
                start_char=sent.start_char,
                end_char=sent.end_char,
                word_count=len(words),
                dependency_distance=round(sentence_dependency_distance(sent), 3),
                parse_depth=sentence_parse_depth(sent),
                clause_count=1 + subs + coords,
                is_fragment=is_sentence_fragment(sent),
                is_dialogue=parsed.is_sentence_dialogue(sent),
            )
        )

    # Paragraph-level profiles
    para_profiles: list[ParagraphProfile] = []
    for para in parsed.paragraphs:
        p_sents = [sp for sp in sent_profiles if sp.paragraph_index == para.index]
        p_words = sum(sp.word_count for sp in p_sents)
        p_mean_sl = safe_div(p_words, len(p_sents))
        p_mean_mdd = safe_div(sum(sp.dependency_distance for sp in p_sents), len(p_sents))
        p_dial = safe_div(sum(1 for sp in p_sents if sp.is_dialogue), len(p_sents))
        p_frags = sum(1 for sp in p_sents if sp.is_fragment)

        # Quick local informational density proxy (nominalizations + nouns/preps)
        p_alpha = [t for s in para.sentences for t in s if t.is_alpha]
        n_a = max(1, len(p_alpha))
        n_nom_noun = sum(
            1
            for t in p_alpha
            if t.pos_ in {"NOUN", "ADP"}
            or (len(t.lower_) >= 6 and t.lower_.endswith(NOMINALIZATION_SUFFIXES))
        )
        para_profiles.append(
            ParagraphProfile(
                index=para.index,
                start_char=para.start_char,
                end_char=para.end_char,
                word_count=p_words,
                sentence_count=len(p_sents),
                mean_sentence_length=round(p_mean_sl, 2),
                mean_dependency_distance=round(p_mean_mdd, 3),
                dialogue_ratio=round(p_dial, 3),
                fragment_count=p_frags,
                informational_density=round(n_nom_noun / n_a, 4),
            )
        )

    # Optional section-level snapshots
    section_analyses: list[SectionAnalysis] = []
    if sections:
        for s_idx, sec in enumerate(sections):
            sec_goal = goal.with_override(sec.goal_override) if goal else None
            sec_parsed = parse_document(sec.text, model_name=spacy_model)
            sec_snap = analyze_snapshot(sec_parsed, goal=sec_goal)
            section_analyses.append(
                SectionAnalysis(
                    index=s_idx,
                    title=sec.title or f"Section {s_idx + 1}",
                    text_function=sec.text_function.value,
                    snapshot=sec_snap,
                )
            )

    # Dialogue vs narration isolation when both have enough words (>= 25 words)
    dialogue_snap: DimensionSnapshot | None = None
    narration_snap: DimensionSnapshot | None = None
    if isolate_dialogue and parsed.dialogue_char_ranges:
        dial_text, narr_text = _split_dialogue_and_narration(parsed)
        if len(dial_text.split()) >= 25:
            dial_goal = goal
            if goal is not None and goal.dialogue_dialect is not None:
                dial_goal = goal.model_copy(update={"dialect": goal.dialogue_dialect})
            dialogue_snap = analyze_snapshot(parse_document(dial_text, model_name=spacy_model), goal=dial_goal)
        if len(narr_text.split()) >= 25:
            narration_snap = analyze_snapshot(parse_document(narr_text, model_name=spacy_model), goal=goal)

    hierarchy = HierarchicalAnalysis(
        document=doc_snapshot,
        sections=section_analyses,
        paragraphs=para_profiles,
        sentences=sent_profiles,
        dialogue_snapshot=dialogue_snap,
        narration_snapshot=narration_snap,
    )
    return parsed, hierarchy
