"""Benchmark 3: Cohesion discrimination & pronoun-ambiguity precision/recall.

Two empirical evaluations:
  A) Local cohesion separation: distinguishes coherent multi-sentence passages
     from sentence-scrambled / topic-broken controls (ROC-AUC).
  B) Pronoun ambiguity detection: precision, recall, and F1 on competing-antecedent
     sentences vs. unambiguous single-referent & pleonastic-'it' controls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from sklearn.metrics import roc_auc_score

from prose_engine.analyzers.cohesion import analyze_cohesion
from prose_engine.analyzers.discourse import analyze_discourse
from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.nlp.pipeline import parse_document


@dataclass(frozen=True)
class CohesionPassage:
    case_id: str
    text: str
    is_coherent: bool


@dataclass(frozen=True)
class PronounCase:
    case_id: str
    text: str
    expect_ambiguous: bool
    note: str = ""


COHESION_PASSAGES: tuple[CohesionPassage, ...] = (
    CohesionPassage(
        "coh_1",
        "The lighthouse keeper climbed the narrow iron staircase before dusk. At the top of the staircase, the keeper trimmed the brass wick and lit the oil lantern. Soon the lantern cast a steady beam across the rocky harbor.",
        True,
    ),
    CohesionPassage(
        "coh_2",
        "Provincial magistrates compiled detailed taxation ledgers throughout the seventeenth century. These taxation ledgers recorded grain levies collected from neighboring parishes. Because the parishes often disputed the levies, the magistrates kept duplicate copies in stone vaults.",
        True,
    ),
    CohesionPassage(
        "coh_3",
        "Mara unfolded the coastal chart across the cedar table. The chart marked three submerged reefs outside the harbor mouth. Studying those reefs, Mara traced a narrow channel through the shoals.",
        True,
    ),
    CohesionPassage(
        "coh_4",
        "Alpine glaciers retreat rapidly when summer temperatures remain above freezing. As the glaciers shrink, meltwater rivers carry heavier sediment loads into valley reservoirs. Engineers monitor those reservoirs to protect seasonal irrigation canals.",
        True,
    ),
    CohesionPassage(
        "coh_5",
        "The violinist tuned her instrument quietly in the timber rehearsal room. Once the instrument held pitch, the ensemble began the slow opening passage. That opening passage established the somber tempo for the entire quartet.",
        True,
    ),
    # Incoherent / topic-broken passages
    CohesionPassage(
        "incoh_1",
        "The lighthouse keeper climbed the narrow iron staircase before dusk. Parliamentary treaties regulated wool exports across northern ports. Purple orchids require humid bark mixtures during winter dormancy.",
        False,
    ),
    CohesionPassage(
        "incoh_2",
        "Provincial magistrates compiled detailed taxation ledgers throughout the century. A copper kettle hissed beside the campsite fire. Telescopes mounted on desert ridges reduce atmospheric distortion.",
        False,
    ),
    CohesionPassage(
        "incoh_3",
        "Mara unfolded the coastal chart across the cedar table. Volcanic basalt cools into hexagonal columns near ancient ridges. Violin bows traditionally use bleached horsehair tightened with rosin.",
        False,
    ),
    CohesionPassage(
        "incoh_4",
        "Alpine glaciers retreat rapidly when summer temperatures stay warm. Medieval bakers stamped bread loaves with guild marks. Submarines rely on sonar pulses inside abyssal trenches.",
        False,
    ),
    CohesionPassage(
        "incoh_5",
        "The violinist tuned her instrument quietly in the rehearsal room. Cargo cranes unload steel containers along tidal piers. Fossilized ferns preserve ancient Permian forest canopies.",
        False,
    ),
)

PRONOUN_CASES: tuple[PronounCase, ...] = (
    # Positive: genuine competing same-class antecedents
    PronounCase(
        "amb_two_men",
        "Marcus confronted Julian beside the iron gate. He drew a folded letter from his coat.",
        True,
        "Both Marcus and Julian are competing antecedents for 'He'.",
    ),
    PronounCase(
        "amb_two_women",
        "Elena met Clara outside the archive. She refused to hand over the ledger.",
        True,
        "Both Elena and Clara are competing antecedents for 'She'.",
    ),
    PronounCase(
        "amb_two_plurals",
        "The merchants warned the sailors before the squall hit. They refused to leave the harbor.",
        True,
        "Both merchants and sailors compete for 'They'.",
    ),
    PronounCase(
        "amb_same_sentence",
        "When Jonah warned Thomas about the bridge, he stepped backward into the fog.",
        True,
        "Competing PERSON referents earlier in the same sentence.",
    ),
    PronounCase(
        "amb_neuter",
        "The lantern struck the mirror on the shelf. It shattered across the floorboards.",
        True,
        "Both lantern and mirror compete for 'It'.",
    ),
    # Negative controls: unambiguous single referent or pleonastic 'it'
    PronounCase(
        "unamb_single_person",
        "Kaelen walked down the damp cobblestone alley alone. He pulled his wool cloak closer.",
        False,
        "Only one person referent in preceding context.",
    ),
    PronounCase(
        "unamb_pleonastic_weather",
        "The lantern flickered beside the wooden door. It was raining steadily outside.",
        False,
        "Expletive/pleonastic weather 'It' must not trigger ambiguity.",
    ),
    PronounCase(
        "unamb_pleonastic_ccomp",
        "The treaty altered the border between the two provinces. It seems likely that trade slowed afterward.",
        False,
        "Expletive 'It seems likely that...' must not trigger ambiguity.",
    ),
    PronounCase(
        "unamb_first_person",
        "Marcus and Julian argued over the route. I stepped between them and pointed toward the pass.",
        False,
        "First-person 'I' is not a competing 3rd-person pronoun.",
    ),
    PronounCase(
        "unamb_single_plural",
        "The northern scouts returned before sunrise. They reported clear roads across the valley.",
        False,
        "Single plural referent ('scouts').",
    ),
)


def run_cohesion_benchmark(spacy_model: str = "en_core_web_sm") -> BenchmarkResult:
    t0 = time.perf_counter()
    diagnostics: list[CaseDiagnostic] = []

    # Part A: Coherent vs incoherent discrimination
    y_coh: list[int] = []
    scores_coh: list[float] = []
    for p in COHESION_PASSAGES:
        parsed = parse_document(p.text, model_name=spacy_model)
        coh = analyze_cohesion(parsed)
        disc = analyze_discourse(parsed)
        combined_score = 0.5 * coh.adjacent_lemma_overlap + 0.3 * coh.entity_continuity_ratio + 0.2 * disc.thematic_progression_continuity
        y_coh.append(1 if p.is_coherent else 0)
        scores_coh.append(combined_score)
        diagnostics.append(
            CaseDiagnostic(
                case_id=p.case_id,
                passed=True,
                expected={"coherent": p.is_coherent},
                observed={
                    "adjacent_overlap": coh.adjacent_lemma_overlap,
                    "entity_continuity": coh.entity_continuity_ratio,
                    "combined_cohesion": round(combined_score, 4),
                },
            )
        )

    cohesion_auc = float(roc_auc_score(y_coh, scores_coh))

    # Part B: Pronoun ambiguity precision / recall / F1
    tp = fp = fn = 0
    for pc in PRONOUN_CASES:
        parsed = parse_document(pc.text, model_name=spacy_model)
        coh = analyze_cohesion(parsed)
        flagged = coh.ambiguous_pronoun_count > 0
        ok = flagged == pc.expect_ambiguous
        if pc.expect_ambiguous and flagged:
            tp += 1
        elif not pc.expect_ambiguous and flagged:
            fp += 1
        elif pc.expect_ambiguous and not flagged:
            fn += 1
        diagnostics.append(
            CaseDiagnostic(
                case_id=pc.case_id,
                passed=ok,
                expected={"ambiguous": pc.expect_ambiguous},
                observed={
                    "flagged": flagged,
                    "candidates": [a.candidate_antecedents for a in coh.ambiguous_pronouns],
                },
                detail=pc.note if ok else f"Expected ambiguous={pc.expect_ambiguous}, got {flagged}",
            )
        )

    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    checks = [
        make_check("cohesion_roc_auc", cohesion_auc, threshold=0.90, comparator=">=", note="Coherent vs topic-broken ROC-AUC"),
        make_check("pronoun_ambiguity_precision", prec, threshold=0.80, comparator=">="),
        make_check("pronoun_ambiguity_recall", rec, threshold=0.80, comparator=">="),
        make_check("pronoun_ambiguity_f1", f1, threshold=0.80, comparator=">="),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="cohesion_and_reference",
        dimension="cohesion+discourse",
        description="Coherent vs. incoherent discrimination (ROC-AUC) and competing-antecedent pronoun precision/recall.",
        sample_count=len(COHESION_PASSAGES) + len(PRONOUN_CASES),
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "cohesion_auc": round(cohesion_auc, 4),
            "pronoun_tp": tp,
            "pronoun_fp": fp,
            "pronoun_fn": fn,
        },
        diagnostics=diagnostics,
    )
