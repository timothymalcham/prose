"""Dimension 3: Syntactic architecture & processing-load analyzer.

Measures dependency distance (MDD), parse tree depth, clause subordination and
coordination, noun-phrase complexity, passive voice, sentence-length distribution,
and sentence fragments (with concrete spans).
"""

from __future__ import annotations

import numpy as np
from spacy.tokens import Span, Token

from prose_engine.analyzers.base import make_span, safe_div, sentence_words
from prose_engine.models.metrics import SyntaxMetrics
from prose_engine.nlp.pipeline import ParsedDocument

SUBORDINATE_DEPS = frozenset({"advcl", "relcl", "ccomp", "xcomp", "acl", "csubj", "csubjpass"})
COORD_DEPS = frozenset({"conj"})
NP_MODIFIER_DEPS = frozenset({"amod", "compound", "prep", "acl", "relcl", "nmod", "appos", "nummod"})


def _token_depth(tok: Token) -> int:
    depth = 0
    curr = tok
    visited = {curr.i}
    while curr.head != curr and curr.head.i not in visited:
        depth += 1
        curr = curr.head
        visited.add(curr.i)
    return depth


def sentence_parse_depth(sent: Span) -> int:
    if not len(sent):
        return 0
    return max(_token_depth(t) for t in sent)


def sentence_dependency_distance(sent: Span) -> float:
    dists = [abs(t.i - t.head.i) for t in sent if not t.is_punct and not t.is_space and t.head != t]
    return safe_div(sum(dists), len(dists))


def is_sentence_fragment(sent: Span) -> bool:
    """Detect sentences lacking an independent finite main predicate.

    Note: In prose_engine, fragments are measured neutrally — they are NOT
    presumed errors; adjudication determines whether they serve voice/rhythm.
    """
    words = sentence_words(sent)
    if not words:
        return False
    # Single-word interjections / dialogue exclamations ("No.", "Wait.")
    if len(words) == 1:
        return words[0].pos_ not in {"VERB"}

    # Check if there is a finite root verb or auxiliary, or imperative root verb
    root = sent.root
    has_finite_main = False
    has_subject = any(t.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"} for t in sent)

    for tok in sent:
        if tok.dep_ == "ROOT":
            if tok.pos_ in {"VERB", "AUX"}:
                if tok.tag_ in {"VBD", "VBP", "VBZ"}:
                    has_finite_main = True
                elif tok.tag_ == "VB" and (
                    any(c.dep_ == "aux" for c in tok.children)
                    or not has_subject  # imperative ("Run.")
                ):
                    has_finite_main = True
                elif tok.tag_ in {"VBG", "VBN"} and any(c.dep_ in {"aux", "auxpass"} for c in tok.children):
                    has_finite_main = True
            elif any(c.dep_ in {"cop", "aux"} and c.tag_ in {"VBD", "VBP", "VBZ", "MD"} for c in tok.children):
                has_finite_main = True

    if not has_finite_main:
        return True

    # Subordinate-only clause fragment (e.g., "Because the gate had already closed.")
    if (
        root.pos_ in {"VERB", "AUX"}
        and words[0].pos_ == "SCONJ"
        and words[0].lower_ in {"because", "although", "though", "unless", "whereas", "while", "since", "if"}
        and not any(t.dep_ in {"advcl", "ccomp", "conj"} for t in sent)
        and len(words) <= 14
    ):
        return True

    return False


def analyze_syntax(parsed: ParsedDocument) -> SyntaxMetrics:
    sentences = parsed.sentences
    if not sentences:
        return SyntaxMetrics()

    sent_lengths: list[int] = []
    dep_distances: list[float] = []
    max_dep_dist = 0.0
    parse_depths: list[int] = []
    sub_clauses_total = 0
    coord_total = 0
    clauses_per_sent_list: list[int] = []
    embedded_heavy_count = 0
    passive_clauses = 0
    finite_clauses = 0
    fragment_count = 0

    fragment_spans = []
    heavy_embedding_spans = []
    complex_np_spans = []

    np_lengths: list[int] = []
    complex_np_count = 0

    for sent_idx, sent in enumerate(sentences):
        words = sentence_words(sent)
        wlen = len(words)
        sent_lengths.append(wlen)

        mdd = sentence_dependency_distance(sent)
        dep_distances.append(mdd)
        for t in sent:
            if not t.is_punct and not t.is_space and t.head != t:
                d = float(abs(t.i - t.head.i))
                if d > max_dep_dist:
                    max_dep_dist = d

        depth = sentence_parse_depth(sent)
        parse_depths.append(depth)

        sent_subs = sum(1 for t in sent if t.dep_ in SUBORDINATE_DEPS)
        sent_coords = sum(1 for t in sent if t.dep_ in COORD_DEPS and t.pos_ in {"VERB", "AUX"})
        sub_clauses_total += sent_subs
        coord_total += sent_coords
        clauses_per_sent_list.append(1 + sent_subs + sent_coords)

        if wlen >= 32 and sent_subs >= 2:
            embedded_heavy_count += 1
            if len(heavy_embedding_spans) < 10:
                heavy_embedding_spans.append(make_span(parsed, sent.start_char, sent.end_char, sent_idx))

        for t in sent:
            if t.dep_ in {"auxpass", "nsubjpass"}:
                passive_clauses += 1
            if t.pos_ in {"VERB", "AUX"} and t.tag_ in {"VBD", "VBP", "VBZ"}:
                finite_clauses += 1

        if is_sentence_fragment(sent):
            fragment_count += 1
            if len(fragment_spans) < 15:
                fragment_spans.append(make_span(parsed, sent.start_char, sent.end_char, sent_idx))

        # Noun-phrase complexity via spaCy noun_chunks
        for chunk in sent.noun_chunks:
            chunk_words = [t for t in chunk if not t.is_punct and not t.is_space]
            if not chunk_words:
                continue
            np_lengths.append(len(chunk_words))
            head = chunk.root
            mod_count = sum(1 for c in head.children if c.dep_ in NP_MODIFIER_DEPS)
            # Also count post-modifying prepositional chains attached to head
            prep_chain = sum(1 for c in head.subtree if c.dep_ == "prep")
            total_mods = mod_count + prep_chain
            if total_mods >= 3 or len(chunk_words) >= 6:
                complex_np_count += 1
                if len(complex_np_spans) < 10:
                    subtree_tokens = list(head.subtree)
                    start_c = min(t.idx for t in subtree_tokens)
                    end_c = max(t.idx + len(t.text) for t in subtree_tokens)
                    complex_np_spans.append(make_span(parsed, start_c, end_c, sent_idx))

    arr = np.array(sent_lengths, dtype=float)
    q25, q50, q75, q90 = np.percentile(arr, [25, 50, 75, 90])

    n_sents = len(sentences)
    return SyntaxMetrics(
        mean_sentence_length=round(float(np.mean(arr)), 3),
        median_sentence_length=round(float(q50), 3),
        sentence_length_iqr=round(float(q75 - q25), 3),
        sentence_length_p90=round(float(q90), 3),
        mean_dependency_distance=round(safe_div(sum(dep_distances), n_sents), 3),
        max_dependency_distance=round(max_dep_dist, 2),
        mean_parse_tree_depth=round(safe_div(sum(parse_depths), n_sents), 3),
        subordination_ratio=round(safe_div(sub_clauses_total, n_sents), 4),
        coordination_ratio=round(safe_div(coord_total, n_sents), 4),
        clauses_per_sentence=round(safe_div(sum(clauses_per_sent_list), n_sents), 3),
        embedded_heavy_sentence_ratio=round(safe_div(embedded_heavy_count, n_sents), 4),
        mean_noun_phrase_length=round(safe_div(sum(np_lengths), len(np_lengths)), 3),
        complex_noun_phrase_ratio=round(safe_div(complex_np_count, len(np_lengths)), 4),
        passive_voice_ratio=round(safe_div(passive_clauses, max(1, finite_clauses)), 4),
        fragment_count=fragment_count,
        fragment_ratio=round(safe_div(fragment_count, n_sents), 4),
        fragment_spans=fragment_spans,
        heavy_embedding_spans=heavy_embedding_spans,
        complex_np_spans=complex_np_spans,
    )
