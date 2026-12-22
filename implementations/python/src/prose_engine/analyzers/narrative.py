"""Dimension 8: Narrative delivery analyzer.

Measures dialogue vs narration proportions, verb tense/aspect distribution,
grammatical person/POV outside dialogue, and action-verb vs stative/modifier
balance.
"""

from __future__ import annotations

from prose_engine.analyzers.base import safe_div
from prose_engine.models.metrics import NarrativeMetrics
from prose_engine.nlp.lexicons import (
    FIRST_PERSON_PRONOUNS,
    SECOND_PERSON_PRONOUNS,
    STATIVE_COPULA_LEMMAS,
    THIRD_PERSON_PRONOUNS,
)
from prose_engine.nlp.pipeline import ParsedDocument


def analyze_narrative(parsed: ParsedDocument) -> NarrativeMetrics:
    total_chars = max(1, len(parsed.text.strip()))
    dialogue_chars = sum(end - start for start, end in parsed.dialogue_char_ranges)
    dialogue_char_ratio = min(1.0, safe_div(dialogue_chars, total_chars))

    n_sents = len(parsed.sentences)
    dialogue_sents = sum(1 for s in parsed.sentences if parsed.is_sentence_dialogue(s))
    dialogue_sent_ratio = safe_div(dialogue_sents, n_sents)

    past_verbs = 0
    present_verbs = 0
    progressive_verbs = 0
    total_verbs = 0
    action_verbs = 0
    stative_verbs = 0
    modifiers = 0

    first_p = 0
    second_p = 0
    third_p = 0

    for tok in parsed.doc:
        if not tok.is_alpha:
            continue
        in_dialogue = parsed.is_char_in_dialogue(tok.idx)

        if tok.pos_ in {"ADJ", "ADV"}:
            modifiers += 1

        if tok.pos_ in {"VERB", "AUX"}:
            total_verbs += 1
            if tok.tag_ == "VBD":
                past_verbs += 1
            elif tok.tag_ in {"VBP", "VBZ"}:
                present_verbs += 1
            elif tok.tag_ == "VBG":
                progressive_verbs += 1

            if tok.pos_ == "VERB":
                if tok.lemma_.lower() in STATIVE_COPULA_LEMMAS:
                    stative_verbs += 1
                else:
                    action_verbs += 1
            elif tok.lemma_.lower() == "be":
                stative_verbs += 1

        # POV pronouns measured outside quoted dialogue so narration POV is isolated
        if tok.pos_ == "PRON" and not in_dialogue:
            low = tok.lower_
            if low in FIRST_PERSON_PRONOUNS:
                first_p += 1
            elif low in SECOND_PERSON_PRONOUNS:
                second_p += 1
            elif low in THIRD_PERSON_PRONOUNS:
                third_p += 1

    tense_denom = max(1, past_verbs + present_verbs)
    pov_denom = max(1, first_p + second_p + third_p)
    verb_type_denom = max(1, action_verbs + stative_verbs)

    return NarrativeMetrics(
        dialogue_char_ratio=round(dialogue_char_ratio, 4),
        dialogue_sentence_ratio=round(dialogue_sent_ratio, 4),
        past_tense_ratio=round(safe_div(past_verbs, tense_denom), 4),
        present_tense_ratio=round(safe_div(present_verbs, tense_denom), 4),
        progressive_aspect_ratio=round(safe_div(progressive_verbs, max(1, total_verbs)), 4),
        first_person_ratio=round(safe_div(first_p, pov_denom), 4),
        second_person_ratio=round(safe_div(second_p, pov_denom), 4),
        third_person_ratio=round(safe_div(third_p, pov_denom), 4),
        action_verb_ratio=round(safe_div(action_verbs, verb_type_denom), 4),
        stative_copula_ratio=round(safe_div(stative_verbs, verb_type_denom), 4),
        modifier_to_verb_ratio=round(safe_div(modifiers, max(1, total_verbs)), 4),
    )
