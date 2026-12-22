"""Dimension 6: Rhythm & cadence analyzer.

Measures sentence-length sequences, burstiness/variation (CV), lag-1
autocorrelation, punctuation pause intervals, syllabic weight, and syntactic
parallelism / anaphora.
"""

from __future__ import annotations

import numpy as np

from prose_engine.analyzers.base import make_span, safe_div, sentence_words
from prose_engine.models.metrics import RhythmMetrics
from prose_engine.nlp.pipeline import ParsedDocument, count_syllables

PAUSE_PUNCT = frozenset({",", ";", ":", "—", "--", "–", "-", ".", "!", "?", "(", ")"})


def analyze_rhythm(parsed: ParsedDocument) -> RhythmMetrics:
    sentences = parsed.sentences
    if not sentences:
        return RhythmMetrics()

    seq = [len(sentence_words(s)) for s in sentences]
    arr = np.array(seq, dtype=float)
    mean_len = float(np.mean(arr))
    cv = safe_div(float(np.std(arr)), mean_len)

    # Lag-1 autocorrelation of sentence lengths (detects rhythmic alternation vs uniform stretches)
    autocorr = 0.0
    if len(arr) >= 4 and float(np.std(arr[:-1])) > 1e-6 and float(np.std(arr[1:])) > 1e-6:
        autocorr = float(np.corrcoef(arr[:-1], arr[1:])[0, 1])

    short_ratio = safe_div(sum(1 for x in seq if x <= 8), len(seq))
    long_ratio = safe_div(sum(1 for x in seq if x >= 28), len(seq))

    # Mean words between punctuation pauses
    intervals: list[int] = []
    curr = 0
    for tok in parsed.doc:
        if tok.is_space:
            continue
        if tok.text in PAUSE_PUNCT or tok.is_punct:
            if curr > 0:
                intervals.append(curr)
                curr = 0
        else:
            curr += 1
    if curr > 0:
        intervals.append(curr)
    mean_interval = safe_div(sum(intervals), len(intervals))

    # Syllable proxies
    syllables = [count_syllables(t.text) for t in parsed.alpha_tokens]
    mean_syl = safe_div(sum(syllables), len(syllables))
    poly_ratio = safe_div(sum(1 for s in syllables if s >= 3), len(syllables))

    # Parallelism / anaphora: consecutive sentences sharing exact 2-word opening or identical 3-POS opening
    parallel_count = 0
    parallel_spans = []
    prev_open_words: tuple[str, ...] | None = None
    prev_open_pos: tuple[str, ...] | None = None
    for sent_idx, sent in enumerate(sentences):
        words = [t for t in sent if t.is_alpha]
        open_words = tuple(t.lower_ for t in words[:2])
        open_pos = tuple(t.pos_ for t in words[:3])
        is_parallel = False
        if prev_open_words and len(open_words) == 2 and open_words == prev_open_words:
            is_parallel = True
        elif prev_open_pos and len(open_pos) == 3 and open_pos == prev_open_pos and len(words) >= 4:
            # Exclude mundane "PRON VERB DET" repetition unless rare/rhetorical
            if open_pos not in {("PRON", "VERB", "DET"), ("DET", "NOUN", "VERB")}:
                is_parallel = True

        if is_parallel:
            parallel_count += 1
            if len(parallel_spans) < 10:
                parallel_spans.append(make_span(parsed, sent.start_char, sent.end_char, sent_idx))

        prev_open_words = open_words if len(open_words) == 2 else None
        prev_open_pos = open_pos if len(open_pos) == 3 else None

    return RhythmMetrics(
        sentence_length_cv=round(cv, 4),
        sentence_length_autocorrelation=round(autocorr, 4),
        short_sentence_ratio=round(short_ratio, 4),
        long_sentence_ratio=round(long_ratio, 4),
        mean_words_between_punctuation=round(mean_interval, 3),
        mean_syllables_per_word=round(mean_syl, 3),
        polysyllabic_word_ratio=round(poly_ratio, 4),
        parallelism_anaphora_count=parallel_count,
        parallelism_ratio=round(safe_div(parallel_count, max(1, len(sentences) - 1)), 4),
        sentence_length_sequence=seq[:200],
        parallel_spans=parallel_spans,
    )
