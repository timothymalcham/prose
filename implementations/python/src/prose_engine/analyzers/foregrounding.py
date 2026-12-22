"""Dimension 7: Figurative & foregrounded language analyzer.

Measures departures from ordinary linguistic expectation (stylistic
foregrounding): unusual modifier/verb-object pairings (sensory/abstract
cross-domain collocations), polysyndeton, sentence-initial conjunctions,
marked syntactic fronting/inversion, and recurring lexical motifs across
paragraphs.
"""

from __future__ import annotations

from collections import Counter

from prose_engine.analyzers.base import make_span, safe_div
from prose_engine.models.metrics import ForegroundingMetrics
from prose_engine.nlp.lexicons import (
    COMMON_CONTENT_LEMMAS,
    CONCRETE_SENSORY_LEMMAS,
    NOMINALIZATION_SUFFIXES,
)
from prose_engine.nlp.pipeline import ParsedDocument

INITIAL_CONJ = frozenset({"and", "but", "or", "yet", "nor", "so"})


def _is_abstract(tok) -> bool:
    low = tok.lower_
    return len(low) >= 6 and low.endswith(NOMINALIZATION_SUFFIXES)


def _is_sensory_concrete(tok) -> bool:
    return tok.lemma_.lower() in CONCRETE_SENSORY_LEMMAS or tok.lower_ in CONCRETE_SENSORY_LEMMAS


def analyze_foregrounding(parsed: ParsedDocument) -> ForegroundingMetrics:
    sentences = parsed.sentences
    if not sentences:
        return ForegroundingMetrics()

    notable_spans = []
    unusual_collocations = 0
    total_mod_pairs = 0
    polysyndeton_count = 0
    initial_conj_count = 0
    marked_inversion_count = 0

    for sent_idx, sent in enumerate(sentences):
        alpha = [t for t in sent if t.is_alpha]
        if not alpha:
            continue

        # 1. Sentence-initial coordinating conjunction ("And the door gave way.")
        if alpha[0].lower_ in INITIAL_CONJ and alpha[0].pos_ == "CCONJ":
            initial_conj_count += 1

        # 2. Polysyndeton: 3+ coordinating conjunctions ("and ... and ... and") in one sentence
        cc_counts = Counter(t.lower_ for t in sent if t.pos_ == "CCONJ" and t.lower_ in {"and", "or", "nor"})
        if any(c >= 3 for c in cc_counts.values()):
            polysyndeton_count += 1
            if len(notable_spans) < 10:
                notable_spans.append(make_span(parsed, sent.start_char, sent.end_char, sent_idx))

        # 3. Cross-domain figurative collocation proxy (e.g., sensory/concrete modifier on abstract noun or vice versa)
        for tok in sent:
            if tok.dep_ in {"amod", "nsubj", "dobj"} and tok.head.pos_ in {"NOUN", "VERB"}:
                total_mod_pairs += 1
                cross_domain = (
                    (_is_sensory_concrete(tok) and _is_abstract(tok.head))
                    or (_is_abstract(tok) and _is_sensory_concrete(tok.head))
                )
                if cross_domain:
                    unusual_collocations += 1
                    if len(notable_spans) < 12:
                        s_c = min(tok.idx, tok.head.idx)
                        e_c = max(tok.idx + len(tok.text), tok.head.idx + len(tok.head.text))
                        notable_spans.append(make_span(parsed, s_c, e_c, sent_idx))

        # 4. Marked inversion / negative fronting ("Never had he seen...", "Down fell the ash.")
        if len(alpha) >= 4 and not sent.text.rstrip().endswith("?"):
            first = alpha[0].lower_
            if first in {"never", "seldom", "rarely", "nowhere", "scarcely", "hardly", "little", "not"}:
                if alpha[1].pos_ == "AUX":
                    marked_inversion_count += 1
                    if len(notable_spans) < 12:
                        notable_spans.append(make_span(parsed, sent.start_char, sent.end_char, sent_idx))

    # 5. Recurring motifs: salient non-common imagery/content lemmas appearing across >=2 distinct paragraphs
    para_presence: Counter[str] = Counter()
    total_lemma_freq: Counter[str] = Counter()
    for para in parsed.paragraphs:
        seen_in_para: set[str] = set()
        for sent in para.sentences:
            for tok in sent:
                if (
                    tok.is_alpha
                    and not tok.is_stop
                    and tok.pos_ in {"NOUN", "ADJ"}
                    and len(tok.lemma_) >= 4
                    and (tok.lemma_.lower() in CONCRETE_SENSORY_LEMMAS or tok.lemma_.lower() not in COMMON_CONTENT_LEMMAS)
                ):
                    lem = tok.lemma_.lower()
                    total_lemma_freq[lem] += 1
                    seen_in_para.add(lem)
        for lem in seen_in_para:
            para_presence[lem] += 1

    recurring_motifs = {
        lem: total_lemma_freq[lem]
        for lem, p_cnt in para_presence.most_common(12)
        if p_cnt >= 2 and total_lemma_freq[lem] >= 3
    }

    n_sents = len(sentences)
    unusual_rate = safe_div(unusual_collocations, max(1, total_mod_pairs))
    init_conj_ratio = safe_div(initial_conj_count, n_sents)
    fg_events = unusual_collocations + polysyndeton_count + marked_inversion_count + initial_conj_count
    fg_density = safe_div(fg_events, n_sents)

    return ForegroundingMetrics(
        unusual_collocation_rate=round(unusual_rate, 4),
        polysyndeton_count=polysyndeton_count,
        sentence_initial_conjunction_ratio=round(init_conj_ratio, 4),
        marked_inversion_count=marked_inversion_count,
        recurring_motif_count=len(recurring_motifs),
        recurring_motifs=recurring_motifs,
        foregrounding_density=round(fg_density, 4),
        notable_spans=notable_spans[:12],
    )
