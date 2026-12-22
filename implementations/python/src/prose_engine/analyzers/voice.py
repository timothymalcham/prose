"""Dimension 10: Idiolect & voice analyzer (topic-resistant stylometry).

Extracts function-word relative frequencies, POS trigram distributions,
punctuation profiles, and sentence-opening syntactic motifs—features shown in
stylometric research to be substantially more resistant to topic confusion than
content words or proper nouns.
"""

from __future__ import annotations

from collections import Counter

from prose_engine.models.metrics import VoiceMetrics
from prose_engine.nlp.lexicons import FUNCTION_WORD_SET, FUNCTION_WORDS
from prose_engine.nlp.pipeline import ParsedDocument

TRACKED_PUNCT = (",", ";", ":", "—", "–", "-", "!", "?", "(", '"', "'")


def analyze_voice(parsed: ParsedDocument) -> VoiceMetrics:
    alpha = parsed.alpha_tokens
    n_alpha = len(alpha)
    n_words = max(1, len(parsed.word_tokens))
    if n_alpha == 0:
        return VoiceMetrics()

    # 1. Function-word relative frequency profile
    fw_counts: Counter[str] = Counter()
    for tok in alpha:
        low = tok.lower_
        if low in FUNCTION_WORD_SET:
            fw_counts[low] += 1

    fw_profile = {
        fw: round(fw_counts[fw] / n_alpha, 5)
        for fw in FUNCTION_WORDS
        if fw_counts[fw] > 0
    }

    # 2. POS trigram relative frequencies (within sentences to avoid cross-boundary artifacts)
    trigram_counts: Counter[str] = Counter()
    total_trigrams = 0
    opening_counts: Counter[str] = Counter()

    for sent in parsed.sentences:
        pos_seq = [t.pos_ for t in sent if not t.is_space]
        if len(pos_seq) >= 2:
            opening_counts[f"{pos_seq[0]}_{pos_seq[1]}"] += 1
        for i in range(len(pos_seq) - 2):
            tri = f"{pos_seq[i]}_{pos_seq[i + 1]}_{pos_seq[i + 2]}"
            trigram_counts[tri] += 1
            total_trigrams += 1

    pos_trigram_profile = {
        tri: round(cnt / max(1, total_trigrams), 5)
        for tri, cnt in trigram_counts.most_common(60)
    }

    n_sents = max(1, len(parsed.sentences))
    opening_profile = {
        k: round(cnt / n_sents, 4) for k, cnt in opening_counts.most_common(20)
    }

    # 3. Punctuation profile (per 1k words)
    punct_counts: Counter[str] = Counter()
    for tok in parsed.doc:
        if tok.text in TRACKED_PUNCT:
            punct_counts[tok.text] += 1
        elif tok.text == "--":
            punct_counts["—"] += 1

    # Also catch raw em-dashes attached to words
    raw_emdash = parsed.text.count("—") + parsed.text.count("--")
    emdash_count = max(punct_counts["—"], raw_emdash)
    punct_counts["—"] = emdash_count

    punct_profile = {
        p: round((cnt / n_words) * 1000.0, 3)
        for p, cnt in punct_counts.items()
        if cnt > 0
    }

    semicolons = (punct_counts[";"] / n_words) * 1000.0
    emdashes = (emdash_count / n_words) * 1000.0
    parentheticals = (parsed.text.count("(") / n_words) * 1000.0
    colons = (punct_counts[":"] / n_words) * 1000.0

    return VoiceMetrics(
        function_word_profile=fw_profile,
        pos_trigram_profile=pos_trigram_profile,
        punctuation_profile=punct_profile,
        sentence_opening_pos_profile=opening_profile,
        semicolon_per_1k_words=round(semicolons, 3),
        emdash_per_1k_words=round(emdashes, 3),
        parenthetical_per_1k_words=round(parentheticals, 3),
        colon_per_1k_words=round(colons, 3),
    )
