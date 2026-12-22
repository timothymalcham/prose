"""Dimension 4: Reference & cohesion analyzer.

Measures adjacent and global lexical cohesion, entity continuity across
sentences (Centering-inspired), paragraph-boundary linkage, connective density
and diversity, and candidate ambiguous third-person pronouns.
"""

from __future__ import annotations

from prose_engine.analyzers.base import make_span, safe_div
from prose_engine.models.metrics import AmbiguousPronounInstance, CohesionMetrics
from prose_engine.nlp.lexicons import (
    ALL_CONNECTIVES,
    NEUTER_PRONOUNS,
    PLURAL_PRONOUNS,
    SINGULAR_ANIM_PRONOUNS,
    THIRD_PERSON_PRONOUNS,
)
from prose_engine.nlp.pipeline import ParsedDocument

CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ"})
_WEATHER_VERBS = frozenset({"rain", "snow", "hail", "sleet", "drizzle", "thunder", "pour", "freeze"})
_NON_ANIM_ENT_TYPES = frozenset({"DATE", "TIME", "MONEY", "PERCENT", "ORDINAL", "CARDINAL", "QUANTITY", "LOC", "FAC"})


def _content_lemmas(sent) -> set[str]:
    return {
        t.lemma_.lower()
        for t in sent
        if t.is_alpha and not t.is_stop and t.pos_ in CONTENT_POS and len(t.lemma_) >= 3
    }


def _entity_salience_set(sent) -> set[str]:
    ents: set[str] = set()
    for ent in sent.ents:
        if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "EVENT"}:
            ents.add(ent.text.lower())
    for tok in sent:
        if tok.dep_ in {"nsubj", "nsubjpass", "dobj", "pobj"} and tok.pos_ in {"NOUN", "PROPN"}:
            ents.add(tok.lemma_.lower())
    return ents


def _candidate_antecedents(sent, pron_lower: str) -> list[str]:
    """Collect syntactically plausible referent NPs in a sentence for a 3rd-person pronoun."""
    candidates: list[str] = []
    seen: set[str] = set()

    if pron_lower in SINGULAR_ANIM_PRONOUNS:
        # Prefer PERSON NER entities and proper nouns in animate argument slots
        # (small NER models often mislabel standalone character names as GPE/ORG/NORP)
        for ent in sent.ents:
            if ent.label_ == "PERSON":
                norm = ent.text.strip()
                if norm.lower() not in seen:
                    seen.add(norm.lower())
                    candidates.append(norm)
        for tok in sent:
            if (
                tok.pos_ == "PROPN"
                and tok.ent_type_ not in _NON_ANIM_ENT_TYPES
                and tok.dep_ in {"nsubj", "nsubjpass", "dobj", "iobj", "conj"}
            ):
                norm = tok.text.strip()
                if norm.lower() not in seen and len(norm) >= 2:
                    seen.add(norm.lower())
                    candidates.append(norm)
    elif pron_lower in PLURAL_PRONOUNS:
        for tok in sent:
            if tok.tag_ in {"NNS", "NNPS"} and tok.dep_ in {"nsubj", "dobj", "pobj", "conj"}:
                norm = tok.text.strip()
                if norm.lower() not in seen:
                    seen.add(norm.lower())
                    candidates.append(norm)
    elif pron_lower in NEUTER_PRONOUNS:
        for tok in sent:
            if tok.tag_ == "NN" and tok.dep_ in {"nsubj", "dobj", "pobj"} and not tok.is_stop:
                norm = tok.text.strip()
                if norm.lower() not in seen:
                    seen.add(norm.lower())
                    candidates.append(norm)
    return candidates


def analyze_cohesion(parsed: ParsedDocument) -> CohesionMetrics:
    sentences = parsed.sentences
    n_sents = len(sentences)
    if n_sents == 0:
        return CohesionMetrics()

    sent_lemmas = [_content_lemmas(s) for s in sentences]
    sent_entities = [_entity_salience_set(s) for s in sentences]

    # Adjacent sentence lexical overlap (Jaccard)
    adj_overlaps: list[float] = []
    entity_cont = 0
    for i in range(1, n_sents):
        a, b = sent_lemmas[i - 1], sent_lemmas[i]
        union = a | b
        adj_overlaps.append(safe_div(len(a & b), len(union)))
        if sent_entities[i - 1] & sent_entities[i]:
            entity_cont += 1

    # Global lexical cohesion: average overlap of each sentence with all non-adjacent sentences (sampled up to 40)
    global_overlaps: list[float] = []
    limit = min(n_sents, 40)
    for i in range(limit):
        for j in range(i + 2, limit):
            a, b = sent_lemmas[i], sent_lemmas[j]
            union = a | b
            if union:
                global_overlaps.append(len(a & b) / len(union))

    # Paragraph boundary overlap
    para_overlaps: list[float] = []
    for i in range(1, len(parsed.paragraphs)):
        prev_sents = parsed.paragraphs[i - 1].sentences
        curr_sents = parsed.paragraphs[i].sentences
        if prev_sents and curr_sents:
            a = _content_lemmas(prev_sents[-1])
            b = _content_lemmas(curr_sents[0])
            union = a | b
            para_overlaps.append(safe_div(len(a & b), len(union)))

    # Connective density & diversity
    found_connectives: list[str] = []
    lower_text = parsed.text.lower()
    for conn in ALL_CONNECTIVES:
        if " " in conn:
            count = lower_text.count(conn)
            if count:
                found_connectives.extend([conn] * count)
    for tok in parsed.alpha_tokens:
        if tok.lower_ in ALL_CONNECTIVES:
            found_connectives.append(tok.lower_)

    word_count = max(1, len(parsed.word_tokens))
    conn_density = (len(found_connectives) / word_count) * 100.0
    conn_diversity = safe_div(len(set(found_connectives)), len(found_connectives))

    # Candidate ambiguous pronoun detection (focus on subject/clause-initial third-person pronouns
    # when >=2 distinct compatible referents were introduced in the previous sentence or same sentence).
    ambiguous: list[AmbiguousPronounInstance] = []
    for sent_idx, sent in enumerate(sentences):
        if parsed.is_sentence_dialogue(sent):
            continue
        prev_sent = sentences[sent_idx - 1] if sent_idx > 0 else None
        for tok in sent:
            low = tok.lower_
            if tok.pos_ != "PRON" or low not in THIRD_PERSON_PRONOUNS:
                continue
            # Ignore pleonastic/expletive "it" ("It was raining", "It is clear that...", "It seems likely that...")
            if tok.dep_ == "expl":
                continue
            if low == "it":
                if tok.head.lemma_.lower() in _WEATHER_VERBS:
                    continue
                if tok.head.lemma_.lower() in {"be", "seem", "appear", "become", "remain", "turn"} and any(
                    d.dep_ in {"ccomp", "xcomp"} for d in tok.head.subtree
                ):
                    continue
            # Focus on grammatical subject or early clause pronouns where attachment matters most
            if tok.dep_ not in {"nsubj", "nsubjpass", "poss", "dobj"}:
                continue

            cands: list[str] = []
            if prev_sent is not None:
                cands.extend(_candidate_antecedents(prev_sent, low))
            # Also check referents occurring earlier in the same sentence
            earlier_slice = sent[: max(0, tok.i - sent.start)]
            for c in _candidate_antecedents(earlier_slice, low):
                if c.lower() not in {x.lower() for x in cands}:
                    cands.append(c)

            if len(cands) >= 2:
                # Higher confidence for competing PERSON antecedents with he/she
                conf = 0.78 if low in SINGULAR_ANIM_PRONOUNS else 0.62
                ambiguous.append(
                    AmbiguousPronounInstance(
                        pronoun=tok.text,
                        candidate_antecedents=cands[:4],
                        span=make_span(parsed, sent.start_char, sent.end_char, sent_idx),
                        confidence=conf,
                    )
                )
                break  # At most one highlight per sentence to avoid spam

    return CohesionMetrics(
        adjacent_lemma_overlap=round(safe_div(sum(adj_overlaps), len(adj_overlaps)), 4),
        global_lexical_cohesion=round(safe_div(sum(global_overlaps), len(global_overlaps)), 4),
        entity_continuity_ratio=round(safe_div(entity_cont, max(1, n_sents - 1)), 4),
        paragraph_boundary_overlap=round(safe_div(sum(para_overlaps), len(para_overlaps)), 4),
        connective_density_per_100_words=round(conn_density, 3),
        connective_diversity=round(conn_diversity, 4),
        ambiguous_pronoun_count=len(ambiguous),
        ambiguous_pronoun_rate_per_100_sents=round(safe_div(len(ambiguous) * 100.0, n_sents), 3),
        ambiguous_pronouns=ambiguous[:15],
    )
