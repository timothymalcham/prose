"""Dimension 9: Multidimensional register analyzer (Biber-inspired).

Models communicative register as bundles of co-occurring linguistic features
along four interpretable axes rather than a single formality/quality ladder:
  1. Informational density (+) vs Involved / Interactive (-)
  2. Narrative (+) vs Expository (-)
  3. Explicit reference (+) vs Situated / Deictic (-)
  4. Abstract / Nominal (+) vs Concrete / Verbal (-)
"""

from __future__ import annotations

import re

from prose_engine.analyzers.base import safe_div
from prose_engine.models.metrics import RegisterMetrics
from prose_engine.nlp.lexicons import (
    CONCRETE_SENSORY_LEMMAS,
    FIRST_PERSON_PRONOUNS,
    NOMINALIZATION_SUFFIXES,
    PRIVATE_VERBS,
    PUBLIC_VERBS,
    SECOND_PERSON_PRONOUNS,
    SITUATED_ADVERBIALS,
    THIRD_PERSON_PRONOUNS,
)
from prose_engine.nlp.pipeline import ParsedDocument

_CONTRACTION_RE = re.compile(r"\b[a-zA-Z]+['’](?:t|re|ve|ll|d|m|s)\b")


def analyze_register(parsed: ParsedDocument) -> RegisterMetrics:
    words = parsed.alpha_tokens
    n_words = len(words)
    if n_words == 0:
        return RegisterMetrics()

    per_100 = 100.0 / n_words

    nouns = 0
    preps = 0
    attr_adjs = 0
    nominalizations = 0
    long_words = 0
    first_second_pron = 0
    third_pron = 0
    private_verbs = 0
    public_verbs = 0
    past_verbs = 0
    present_verbs = 0
    passive_aux = 0
    wh_relatives = 0
    situated_advs = 0
    demonstratives = 0
    concrete_words = 0
    action_verbs = 0

    for tok in words:
        low = tok.lower_
        lem = tok.lemma_.lower()
        if len(low) >= 7:
            long_words += 1
        if tok.pos_ in {"NOUN", "PROPN"}:
            nouns += 1
        if tok.pos_ == "ADP":
            preps += 1
        if tok.pos_ == "ADJ" and tok.dep_ == "amod":
            attr_adjs += 1
        if len(low) >= 6 and low.endswith(NOMINALIZATION_SUFFIXES):
            nominalizations += 1
        if low in FIRST_PERSON_PRONOUNS or low in SECOND_PERSON_PRONOUNS:
            first_second_pron += 1
        elif low in THIRD_PERSON_PRONOUNS:
            third_pron += 1
        if tok.pos_ == "VERB":
            if lem in PRIVATE_VERBS:
                private_verbs += 1
            if lem in PUBLIC_VERBS:
                public_verbs += 1
            if lem not in {"be", "seem", "appear", "remain", "become"}:
                action_verbs += 1
        if tok.tag_ == "VBD":
            past_verbs += 1
        elif tok.tag_ in {"VBP", "VBZ"}:
            present_verbs += 1
        if tok.dep_ in {"auxpass", "nsubjpass"}:
            passive_aux += 1
        if tok.tag_ in {"WDT", "WP", "WP$"} and tok.head.dep_ == "relcl":
            wh_relatives += 1
        if low in SITUATED_ADVERBIALS:
            situated_advs += 1
        if low in {"this", "that", "these", "those"} and tok.pos_ == "PRON":
            demonstratives += 1
        if lem in CONCRETE_SENSORY_LEMMAS or low in CONCRETE_SENSORY_LEMMAS:
            concrete_words += 1

    contractions = len(_CONTRACTION_RE.findall(parsed.text))
    n_sents = max(1, len(parsed.sentences))
    q_exclam = sum(1 for s in parsed.sentences if s.text.rstrip().endswith(("?", "!")))
    q_exclam_ratio = safe_div(q_exclam, n_sents)

    # Convert to per-100-word rates for transparent linear combinations
    r_noun = nouns * per_100
    r_prep = preps * per_100
    r_attr_adj = attr_adjs * per_100
    r_nom = nominalizations * per_100
    r_long = long_words * per_100
    r_12p = first_second_pron * per_100
    r_3p = third_pron * per_100
    r_priv = private_verbs * per_100
    r_pub = public_verbs * per_100
    r_past = past_verbs * per_100
    r_pres = present_verbs * per_100
    r_pass = passive_aux * per_100
    r_wh = wh_relatives * per_100
    r_sit = situated_advs * per_100
    r_dem = demonstratives * per_100
    r_conc = concrete_words * per_100
    r_act = action_verbs * per_100
    r_contr = contractions * per_100

    # Axis 1: Informational (+) vs Involved (-)
    info_pos = 0.08 * (r_noun - 20.0) + 0.12 * (r_prep - 10.0) + 0.15 * (r_attr_adj - 5.0) + 0.25 * (r_nom - 2.5) + 0.05 * (r_long - 20.0)
    involved_neg = 0.20 * r_12p + 0.35 * r_contr + 0.30 * r_priv + 2.5 * q_exclam_ratio
    dim_info_vs_involved = info_pos - involved_neg

    # Axis 2: Narrative (+) vs Expository (-)
    narr_pos = 0.22 * r_past + 0.20 * r_3p + 0.45 * r_pub
    expos_neg = 0.16 * r_pres + 0.30 * r_pass + 0.22 * r_nom + 0.10 * r_attr_adj
    dim_narr_vs_expos = narr_pos - expos_neg

    # Axis 3: Explicit (+) vs Situated (-)
    expl_pos = 0.60 * r_wh + 0.25 * r_nom + 0.08 * r_prep
    sit_neg = 0.45 * r_sit + 0.35 * r_dem + 0.12 * r_12p
    dim_expl_vs_sit = expl_pos - sit_neg

    # Axis 4: Abstract/Nominal (+) vs Concrete/Verbal (-)
    abs_pos = 0.40 * r_nom + 0.35 * r_pass + 0.08 * (r_long - 18.0)
    conc_neg = 0.35 * r_conc + 0.14 * r_act
    dim_abs_vs_conc = abs_pos - conc_neg

    return RegisterMetrics(
        informational_vs_involved=round(dim_info_vs_involved, 3),
        narrative_vs_expository=round(dim_narr_vs_expos, 3),
        explicit_vs_situated=round(dim_expl_vs_sit, 3),
        abstract_vs_concrete=round(dim_abs_vs_conc, 3),
        nominalization_per_100_words=round(r_nom, 3),
        contraction_per_100_words=round(r_contr, 3),
        question_exclamation_ratio=round(q_exclam_ratio, 4),
    )
