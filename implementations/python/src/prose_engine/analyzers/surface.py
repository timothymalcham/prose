"""Dimension 1: Surface correctness analyzer (with explicit dialect controls).

Detects high-constraint mechanical issues:
- accidental immediate duplicate words ("the the")
- malformed punctuation (unmatched quotes/parens, double punctuation, missing space)
- internal character/proper-noun naming inconsistencies (fuzzy edit distance on NER entities)
- clear subject-verb agreement mismatches (strictly gated by dialect policy)
"""

from __future__ import annotations

import re
from collections import Counter

from prose_engine.analyzers.base import make_span, safe_div
from prose_engine.models.goals import WriterGoalProfile
from prose_engine.models.metrics import SurfaceIssueInstance, SurfaceMetrics
from prose_engine.nlp.pipeline import ParsedDocument

_DOUBLE_PUNCT_RE = re.compile(r"([,;:])\s*\1")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")

# Intentional rhetorical reduplications that should not be flagged as accidental duplicates
_LEGIT_DUPLICATES = frozenset({"had", "that", "very", "so", "no", "yes", "ha", "bye"})


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def analyze_surface(
    parsed: ParsedDocument,
    goal: WriterGoalProfile | None = None,
) -> SurfaceMetrics:
    word_count = len(parsed.word_tokens)
    sentence_count = len(parsed.sentences)
    paragraph_count = len(parsed.paragraphs)
    issues: list[SurfaceIssueInstance] = []

    duplicate_count = 0
    malformed_punct_count = 0
    naming_inconsistency_count = 0
    agreement_count = 0

    standard_english = goal.is_standard_edited_english() if goal is not None else True

    # 1. Immediate duplicate words within a sentence
    for sent_idx, sent in enumerate(parsed.sentences):
        prev_tok = None
        for tok in sent:
            if tok.is_space:
                continue
            if tok.is_punct:
                prev_tok = None
                continue
            if (
                prev_tok is not None
                and tok.is_alpha
                and prev_tok.is_alpha
                and tok.lower_ == prev_tok.lower_
                and tok.lower_ not in _LEGIT_DUPLICATES
            ):
                duplicate_count += 1
                issues.append(
                    SurfaceIssueInstance(
                        kind="duplicate_token",
                        detail=f"Repeated adjacent word '{prev_tok.text} {tok.text}'.",
                        span=make_span(parsed, prev_tok.idx, tok.idx + len(tok.text), sent_idx),
                        confidence=0.92,
                        dialect_sensitive=False,
                    )
                )
            prev_tok = tok

    # 2. Malformed punctuation (unmatched parentheses/quotes, duplicate commas/semicolons)
    for match in _DOUBLE_PUNCT_RE.finditer(parsed.text):
        malformed_punct_count += 1
        issues.append(
            SurfaceIssueInstance(
                kind="malformed_punctuation",
                detail=f"Repeated punctuation sequence '{match.group(0)}'.",
                span=make_span(parsed, match.start(), match.end()),
                confidence=0.9,
            )
        )

    for match in _SPACE_BEFORE_PUNCT_RE.finditer(parsed.text):
        # Ignore ellipses or intentional spacing inside quotes edge cases
        if match.group(1) == "." and parsed.text[match.start() : match.end() + 2].endswith("..."):
            continue
        malformed_punct_count += 1
        issues.append(
            SurfaceIssueInstance(
                kind="malformed_punctuation",
                detail=f"Unexpected space before '{match.group(1)}'.",
                span=make_span(parsed, max(0, match.start() - 8), min(len(parsed.text), match.end() + 4)),
                confidence=0.82,
            )
        )

    # Check unmatched parentheses per paragraph
    for para in parsed.paragraphs:
        if para.text.count("(") != para.text.count(")"):
            malformed_punct_count += 1
            issues.append(
                SurfaceIssueInstance(
                    kind="malformed_punctuation",
                    detail="Unmatched parenthesis in paragraph.",
                    span=make_span(parsed, para.start_char, min(para.end_char, para.start_char + 120)),
                    confidence=0.88,
                )
            )
        # Straight double quotes should generally pair within a paragraph unless multi-para speech
        straight_quotes = para.text.count('"')
        if straight_quotes % 2 == 1 and not para.text.lstrip().startswith('"'):
            malformed_punct_count += 1
            issues.append(
                SurfaceIssueInstance(
                    kind="malformed_punctuation",
                    detail="Unclosed quotation mark in paragraph.",
                    span=make_span(parsed, para.start_char, min(para.end_char, para.start_char + 120)),
                    confidence=0.76,
                )
            )

    # 3. Internal proper-noun / character naming inconsistencies (edit distance == 1 on single-token PERSON/GPE/ORG or PROPN)
    entity_counts: Counter[str] = Counter()
    entity_spans: dict[str, tuple[int, int]] = {}
    for ent in parsed.doc.ents:
        if ent.label_ in {"PERSON", "GPE", "ORG"}:
            name = ent.text.strip()
            if len(name) >= 5 and name.isalpha() and name[0].isupper():
                entity_counts[name] += 1
                entity_spans.setdefault(name, (ent.start_char, ent.end_char))

    # Also collect single-token PROPNs (catches invented fantasy/sci-fi character & place names missed by small NER)
    _non_name_ent_types = {"DATE", "TIME", "CARDINAL", "ORDINAL", "MONEY", "PERCENT", "QUANTITY", "LANGUAGE"}
    for tok in parsed.doc:
        if (
            tok.pos_ == "PROPN"
            and tok.ent_type_ not in _non_name_ent_types
            and len(tok.text) >= 5
            and tok.is_alpha
            and tok.text[0].isupper()
        ):
            name = tok.text
            if name not in entity_spans:
                entity_spans[name] = (tok.idx, tok.idx + len(name))
            # Avoid double-counting if already counted via single-token NER span
            if not any(ent.start == tok.i and ent.end == tok.i + 1 and ent.label_ in {"PERSON", "GPE", "ORG"} for ent in parsed.doc.ents):
                entity_counts[name] += 1

    names = sorted(entity_counts.keys())
    reported_pairs: set[tuple[str, str]] = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a.lower() == b.lower():
                continue
            # Avoid possessive or plural morphological variants
            if a.rstrip("s") == b.rstrip("s"):
                continue
            if abs(len(a) - len(b)) <= 1 and a[0] == b[0] and _levenshtein(a, b) == 1:
                pair = (a, b)
                if pair not in reported_pairs:
                    reported_pairs.add(pair)
                    naming_inconsistency_count += 1
                    less_common = a if entity_counts[a] <= entity_counts[b] else b
                    more_common = b if less_common == a else a
                    s_char, e_char = entity_spans[less_common]
                    issues.append(
                        SurfaceIssueInstance(
                            kind="naming_inconsistency",
                            detail=(
                                f"Possible naming inconsistency: '{less_common}' "
                                f"({entity_counts[less_common]}x) vs '{more_common}' "
                                f"({entity_counts[more_common]}x)."
                            ),
                            span=make_span(parsed, s_char, e_char),
                            confidence=0.78,
                        )
                    )

    # 4. Clear subject-verb agreement checks (strictly gated on standard English + non-dialogue)
    if standard_english:
        for sent_idx, sent in enumerate(parsed.sentences):
            if parsed.is_sentence_dialogue(sent):
                continue  # Never police dialogue grammar as standard-register error
            for tok in sent:
                if tok.dep_ in {"nsubj", "nsubjpass"} and tok.head.pos_ in {"VERB", "AUX"}:
                    verb = tok.head
                    # Skip coordinated subjects ("Alice and Bob are...")
                    if any(child.dep_ == "conj" for child in tok.children):
                        continue
                    # Skip modal auxiliaries ("he can go", "they might be")
                    if any(c.tag_ == "MD" for c in verb.children):
                        continue

                    # In progressive/passive/perfect clauses, agreement is carried by the finite auxiliary
                    aux_children = [
                        c for c in verb.children
                        if c.dep_ in {"aux", "auxpass"} and c.tag_ in {"VBD", "VBP", "VBZ"}
                    ]
                    agreeing = aux_children[0] if aux_children else verb

                    subj_lower = tok.lower_
                    verb_tag = agreeing.tag_
                    verb_lower = agreeing.lower_

                    # High-precision pronoun/singular-noun agreement rules
                    mismatch = False
                    if subj_lower in {"he", "she", "it"} and verb_lower in {"are", "were", "have", "do"}:
                        mismatch = True
                    elif subj_lower in {"they", "we"} and verb_lower in {"is", "was", "has", "does"}:
                        mismatch = True
                    elif subj_lower == "i" and verb_lower in {"is", "are", "has", "does"}:
                        mismatch = True
                    elif (
                        tok.tag_ == "NN"
                        and verb_tag == "VBP"
                        and verb_lower not in {"be", "am"}
                        and agreeing == verb
                        and not any(c.dep_ == "aux" for c in verb.children)
                        and not any(c.lower_ in {"all", "many", "several", "both"} for c in tok.children)
                    ):
                        # Guard against collective nouns or bare infinitives
                        if tok.lemma_ not in {"people", "police", "staff", "folk", "cattle"}:
                            mismatch = True
                    elif (
                        tok.tag_ == "NNS"
                        and verb_tag == "VBZ"
                        and tok.lemma_ not in {"news", "mathematics", "physics", "politics", "economics", "series", "species"}
                    ):
                        mismatch = True

                    if mismatch:
                        agreement_count += 1
                        start_c = min(tok.idx, agreeing.idx)
                        end_c = max(tok.idx + len(tok.text), agreeing.idx + len(agreeing.text))
                        issues.append(
                            SurfaceIssueInstance(
                                kind="agreement_mismatch",
                                detail=f"Subject '{tok.text}' and verb '{agreeing.text}' may not agree under standard edited English.",
                                span=make_span(parsed, start_c, end_c, sent_idx),
                                confidence=0.74,
                                dialect_sensitive=True,
                            )
                        )

    total_flags = duplicate_count + malformed_punct_count + naming_inconsistency_count + agreement_count
    flags_per_1k = safe_div(total_flags * 1000.0, word_count)

    return SurfaceMetrics(
        word_count=word_count,
        sentence_count=sentence_count,
        paragraph_count=paragraph_count,
        duplicate_word_count=duplicate_count,
        malformed_punctuation_count=malformed_punct_count,
        naming_inconsistency_count=naming_inconsistency_count,
        agreement_mismatch_count=agreement_count,
        total_surface_flags_per_1k_words=round(flags_per_1k, 3),
        issues=issues[:40],
    )
