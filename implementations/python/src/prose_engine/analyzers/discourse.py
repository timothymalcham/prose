"""Dimension 5: Discourse organization analyzer.

Measures paragraph structure, explicit paragraph transitions, rhetorical
connective balance (causal, contrastive, additive, temporal), epistemic hedging,
evidence/citation markers, and thematic progression continuity.
"""

from __future__ import annotations

import numpy as np

from prose_engine.analyzers.base import safe_div, sentence_words
from prose_engine.models.metrics import DiscourseMetrics
from prose_engine.nlp.lexicons import (
    ALL_CONNECTIVES,
    CONNECTIVES_ADDITIVE,
    CONNECTIVES_CAUSAL,
    CONNECTIVES_CONTRASTIVE,
    CONNECTIVES_TEMPORAL,
    EVIDENCE_CITATION_MARKERS,
    HEDGING_MARKERS,
)
from prose_engine.nlp.pipeline import ParsedDocument


def _count_lexicon_hits(parsed: ParsedDocument, lexicon: frozenset[str]) -> int:
    hits = 0
    lower_text = parsed.text.lower()
    for term in lexicon:
        if " " in term:
            hits += lower_text.count(term)
    for tok in parsed.alpha_tokens:
        if tok.lower_ in lexicon or tok.lemma_.lower() in lexicon:
            hits += 1
    return hits


def analyze_discourse(parsed: ParsedDocument) -> DiscourseMetrics:
    paras = parsed.paragraphs
    word_count = max(1, len(parsed.word_tokens))
    if not paras:
        return DiscourseMetrics()

    para_sent_counts = [len(p.sentences) for p in paras]
    para_word_counts = [
        sum(len(sentence_words(s)) for s in p.sentences) or len(p.text.split())
        for p in paras
    ]
    arr_words = np.array(para_word_counts, dtype=float)
    mean_pw = float(np.mean(arr_words))
    cv_pw = safe_div(float(np.std(arr_words)), mean_pw)

    # Explicit paragraph transitions: opening 4 words of paragraph (excluding first paragraph) contain a connective
    explicit_transitions = 0
    for para in paras[1:]:
        if not para.sentences:
            continue
        first_sent = para.sentences[0]
        opening_words = [t.lower_ for t in first_sent[:5] if t.is_alpha]
        opening_phrase = " ".join(opening_words)
        if any(w in ALL_CONNECTIVES for w in opening_words) or any(
            c in opening_phrase for c in ALL_CONNECTIVES if " " in c
        ):
            explicit_transitions += 1

    explicit_ratio = safe_div(explicit_transitions, max(1, len(paras) - 1))

    # Rhetorical connective balance (per 100 words)
    causal_rate = (_count_lexicon_hits(parsed, CONNECTIVES_CAUSAL) / word_count) * 100.0
    contrast_rate = (_count_lexicon_hits(parsed, CONNECTIVES_CONTRASTIVE) / word_count) * 100.0
    additive_rate = (_count_lexicon_hits(parsed, CONNECTIVES_ADDITIVE) / word_count) * 100.0
    temporal_rate = (_count_lexicon_hits(parsed, CONNECTIVES_TEMPORAL) / word_count) * 100.0

    hedging_rate = (_count_lexicon_hits(parsed, HEDGING_MARKERS) / word_count) * 100.0
    evidence_rate = (_count_lexicon_hits(parsed, EVIDENCE_CITATION_MARKERS) / word_count) * 100.0

    # Thematic progression continuity (constant or linear theme-rheme chaining):
    # Does sentence i's grammatical subject reuse any noun/entity from sentence i-1?
    thematic_links = 0
    sentences = parsed.sentences
    for i in range(1, len(sentences)):
        prev_nouns = {
            t.lemma_.lower()
            for t in sentences[i - 1]
            if t.pos_ in {"NOUN", "PROPN"} and len(t.lemma_) >= 3
        }
        curr_subjs = {
            t.lemma_.lower()
            for t in sentences[i]
            if t.dep_ in {"nsubj", "nsubjpass"} and t.pos_ in {"NOUN", "PROPN"}
        }
        if prev_nouns & curr_subjs:
            thematic_links += 1

    thematic_cont = safe_div(thematic_links, max(1, len(sentences) - 1))

    return DiscourseMetrics(
        mean_paragraph_sentences=round(safe_div(sum(para_sent_counts), len(paras)), 3),
        mean_paragraph_words=round(mean_pw, 2),
        paragraph_length_cv=round(cv_pw, 4),
        explicit_paragraph_transition_ratio=round(explicit_ratio, 4),
        causal_connective_rate=round(causal_rate, 3),
        contrastive_connective_rate=round(contrast_rate, 3),
        additive_connective_rate=round(additive_rate, 3),
        temporal_connective_rate=round(temporal_rate, 3),
        hedging_epistemic_rate=round(hedging_rate, 3),
        evidence_citation_marker_rate=round(evidence_rate, 3),
        thematic_progression_continuity=round(thematic_cont, 4),
    )
