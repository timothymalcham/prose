"""Dimension 2: Lexical profile analyzer.

Measures vocabulary texture, length-independent lexical diversity (MATTR, MTLD),
frequency/sophistication proxies, concreteness vs abstraction, terminology
concentration, and local content-lemma repetition.
"""

from __future__ import annotations

from collections import Counter

from prose_engine.analyzers.base import make_span, safe_div
from prose_engine.models.metrics import LexicalMetrics
from prose_engine.nlp.lexicons import (
    COMMON_CONTENT_LEMMAS,
    CONCRETE_SENSORY_LEMMAS,
    FUNCTION_WORD_SET,
    NOMINALIZATION_SUFFIXES,
)
from prose_engine.nlp.pipeline import ParsedDocument

CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV"})


def _compute_mattr(lemmas: list[str], window: int = 50) -> float:
    if not lemmas:
        return 0.0
    if len(lemmas) <= window:
        return len(set(lemmas)) / len(lemmas)
    ratios = []
    for i in range(len(lemmas) - window + 1):
        chunk = lemmas[i : i + window]
        ratios.append(len(set(chunk)) / window)
    return sum(ratios) / len(ratios)


def _compute_mtld_direction(lemmas: list[str], threshold: float = 0.72) -> float:
    if not lemmas:
        return 0.0
    factors = 0.0
    token_count = 0
    seen: set[str] = set()
    for lemma in lemmas:
        token_count += 1
        seen.add(lemma)
        ttr = len(seen) / token_count
        if ttr <= threshold:
            factors += 1.0
            token_count = 0
            seen.clear()
    if token_count > 0:
        ttr = len(seen) / token_count
        if ttr < 1.0:
            factors += (1.0 - ttr) / (1.0 - threshold)
    if factors <= 0:
        return float(len(lemmas))
    return len(lemmas) / factors


def _compute_mtld(lemmas: list[str], threshold: float = 0.72) -> float:
    if len(lemmas) < 10:
        return float(len(set(lemmas)))
    fwd = _compute_mtld_direction(lemmas, threshold)
    bwd = _compute_mtld_direction(list(reversed(lemmas)), threshold)
    return (fwd + bwd) / 2.0


def analyze_lexical(parsed: ParsedDocument) -> LexicalMetrics:
    alpha = parsed.alpha_tokens
    total_alpha = len(alpha)
    if total_alpha == 0:
        return LexicalMetrics()

    lemmas = [t.lemma_.lower() for t in alpha]
    unique_lemmas = len(set(lemmas))
    ttr = safe_div(unique_lemmas, total_alpha)
    mattr = _compute_mattr(lemmas, window=50)
    mtld = _compute_mtld(lemmas)

    mean_word_len = sum(len(t.text) for t in alpha) / total_alpha
    function_count = sum(1 for t in alpha if t.lower_ in FUNCTION_WORD_SET or t.pos_ in {"DET", "ADP", "CCONJ", "SCONJ", "AUX", "PART", "PRON"})
    content_tokens = [t for t in alpha if t.pos_ in CONTENT_POS and not t.is_stop]
    content_count = len(content_tokens)

    # Frequency/rarity proxy: combines non-membership in high-frequency lexicon + word length + morphological complexity
    rarity_scores: list[float] = []
    rare_count = 0
    abstract_count = 0
    concrete_count = 0

    for tok in content_tokens:
        low = tok.lower_
        lem = tok.lemma_.lower()
        in_common = lem in COMMON_CONTENT_LEMMAS or low in COMMON_CONTENT_LEMMAS
        len_score = min(1.0, max(0.0, (len(low) - 4) / 8.0))
        is_nom = len(low) >= 6 and low.endswith(NOMINALIZATION_SUFFIXES)
        if is_nom:
            abstract_count += 1
        if lem in CONCRETE_SENSORY_LEMMAS or low in CONCRETE_SENSORY_LEMMAS:
            concrete_count += 1

        if in_common:
            score = 0.15 * len_score
        else:
            score = 0.5 + 0.5 * len_score
            if len(low) >= 8 or is_nom:
                rare_count += 1
        rarity_scores.append(score)

    mean_freq_proxy = safe_div(sum(rarity_scores), len(rarity_scores))
    rare_ratio = safe_div(rare_count, content_count)
    abstract_ratio = safe_div(abstract_count, content_count)
    concreteness_proxy = safe_div(concrete_count, max(1, concrete_count + abstract_count), default=0.5)

    # Terminology concentration: share of content tokens occupied by the top 5 non-common nouns/adjectives
    domain_lemmas = [
        t.lemma_.lower()
        for t in content_tokens
        if t.pos_ in {"NOUN", "PROPN", "ADJ"}
        and t.lemma_.lower() not in COMMON_CONTENT_LEMMAS
        and len(t.lemma_) >= 4
    ]
    domain_counts = Counter(domain_lemmas)
    top_domain_sum = sum(c for _, c in domain_counts.most_common(5))
    terminology_concentration = safe_div(top_domain_sum, max(1, len(content_tokens)))

    # Local lemma repetition: non-common content lemma repeating within 25 content words
    local_repeats = 0
    repeat_spans = []
    content_counts = Counter(
        t.lemma_.lower()
        for t in content_tokens
        if len(t.lemma_) >= 4 and t.lemma_.lower() not in {"have", "make", "take", "come", "give", "know", "think", "look", "feel", "seem"}
    )

    last_seen: dict[str, int] = {}
    for idx, tok in enumerate(content_tokens):
        lem = tok.lemma_.lower()
        if len(lem) < 4 or lem in COMMON_CONTENT_LEMMAS:
            continue
        prev = last_seen.get(lem)
        if prev is not None and (idx - prev) <= 20:
            local_repeats += 1
            if len(repeat_spans) < 12:
                repeat_spans.append(make_span(parsed, tok.idx, tok.idx + len(tok.text)))
        last_seen[lem] = idx

    local_rep_rate = safe_div(local_repeats, max(1, content_count))
    top_repeated = {k: v for k, v in content_counts.most_common(8) if v >= 3}

    return LexicalMetrics(
        unique_lemma_count=unique_lemmas,
        type_token_ratio=round(ttr, 4),
        mattr=round(mattr, 4),
        mtld=round(mtld, 2),
        mean_word_length=round(mean_word_len, 3),
        mean_frequency_rank_proxy=round(mean_freq_proxy, 4),
        rare_content_word_ratio=round(rare_ratio, 4),
        function_word_ratio=round(safe_div(function_count, total_alpha), 4),
        content_word_density=round(safe_div(content_count, total_alpha), 4),
        abstract_suffix_ratio=round(abstract_ratio, 4),
        concreteness_proxy=round(concreteness_proxy, 4),
        terminology_concentration=round(terminology_concentration, 4),
        local_lemma_repetition_rate=round(local_rep_rate, 4),
        top_repeated_lemmas=top_repeated,
        repeated_lemma_spans=repeat_spans,
    )
