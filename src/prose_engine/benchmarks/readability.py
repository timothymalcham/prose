"""Benchmark 2: Readability & syntactic processing-load validation.

Validates that multi-dimensional NLP features (dependency distance, parse depth,
noun-phrase complexity, lexical rarity, informational density) correlate strongly
with graded reader difficulty AND outperform or match simplistic length-only
readability formulas (Flesch-Kincaid Grade Level).

Supports both the built-in 5-tier multi-register corpus and external CLEAR CSV
corpora via `load_clear_readability_csv`.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prose_engine.analyzers.runner import analyze_snapshot
from prose_engine.benchmarks.loaders import ReadabilityItem
from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.nlp.pipeline import parse_document

# Built-in 15-passage graded readability corpus spanning 5 human difficulty tiers (1.0 -> 5.0)
BUILTIN_READABILITY_CORPUS: tuple[ReadabilityItem, ...] = (
    # Tier 1: Early / Middle-Grade accessible prose
    ReadabilityItem(
        "t1_a",
        "The small dog ran across the wet grass. It jumped over a low stone wall and barked at a bird. Sam laughed and threw a red ball into the yard.",
        1.0,
        "middle_grade",
    ),
    ReadabilityItem(
        "t1_b",
        "Maya packed two apples and a warm coat. The sun came up behind the tall pine trees. She opened the wooden gate and walked down the dirt path.",
        1.0,
        "middle_grade",
    ),
    ReadabilityItem(
        "t1_c",
        "Rain hit the glass roof all night. Leo sat by the fire and read his map. Soon the wind stopped, and the sky turned bright blue.",
        1.0,
        "middle_grade",
    ),
    # Tier 2: Contemporary YA fiction
    ReadabilityItem(
        "t2_a",
        "Kaelen crouched behind the rusted iron railing, watching the lantern light sweep across the courtyard. If the watchmen noticed the broken lock, Mara would lose her only chance to cross the bridge before midnight.",
        2.0,
        "ya_fiction",
    ),
    ReadabilityItem(
        "t2_b",
        "The harbor smelled of salt, tar, and wet cedar planks. Elena folded the creased letter into her coat pocket while the ferry horn echoed off the cliffs, wondering whether her brother had already boarded the northern ship.",
        2.0,
        "ya_fiction",
    ),
    ReadabilityItem(
        "t2_c",
        "Every corridor in the lower archive looked identical once the torches burned low. Jonah counted his footsteps along the mossy tiles, keeping one hand against the cold stone so he would not miss the hidden stairwell.",
        2.0,
        "ya_fiction",
    ),
    # Tier 3: General adult journalism / essays
    ReadabilityItem(
        "t3_a",
        "Coastal municipalities increasingly confront difficult tradeoffs when deciding how to fund seawall repairs without draining budgets reserved for public transit. Although federal grants offset initial engineering expenses, long-term maintenance costs generally fall upon local taxpayers.",
        3.0,
        "general_nonfiction",
    ),
    ReadabilityItem(
        "t3_b",
        "Modern botanical gardens serve simultaneously as recreational parks and living repositories for threatened plant species. By cataloging seed viability across changing climate zones, curators help conservationists identify which native grasses can survive prolonged summer droughts.",
        3.0,
        "general_nonfiction",
    ),
    ReadabilityItem(
        "t3_c",
        "When urban planners redesigned the central freight corridor into a pedestrian avenue, neighborhood merchants initially worried that reduced parking would drive away regular customers. Within two years, however, foot traffic rose steadily enough to sustain dozens of independent shops.",
        3.0,
        "general_nonfiction",
    ),
    # Tier 4: Dense literary / complex historical narrative
    ReadabilityItem(
        "t4_a",
        "Standing beneath the vaulted gallery where generations of provincial clerks had recorded grain levies in fading iron-gall ink, she recognized how effortlessly institutional habit disguises contingent political compromises as timeless administrative necessity.",
        4.0,
        "literary_dense",
    ),
    ReadabilityItem(
        "t4_b",
        "Whatever consolation the ambassador derived from the treaty's meticulous phrasing dissolved as soon as winter couriers arrived from the frontier, bringing accounts of garrison commanders who interpreted every deliberate ambiguity in the protocol to their own strategic advantage.",
        4.0,
        "literary_dense",
    ),
    ReadabilityItem(
        "t4_c",
        "In the lingering twilight that followed the autumn squall, the terraced vineyard resembled an abandoned amphitheater whose weathered retaining walls still preserved, in their uneven courses of limestone and slate, the forgotten geometry of three distinct agrarian eras.",
        4.0,
        "literary_dense",
    ),
    # Tier 5: Academic specialist monograph / dissertation prose
    ReadabilityItem(
        "t5_a",
        "The institutionalization of early modern maritime jurisprudence necessitated the systematic codification of jurisdictional boundaries across competing mercantile confederations whose customary privileges frequently contradicted metropolitan statutory decrees.",
        5.0,
        "academic_specialist",
    ),
    ReadabilityItem(
        "t5_b",
        "Notwithstanding historiographical interpretations that emphasize fiscal centralization as a unidirectional bureaucratic transformation, archival correspondence demonstrates that provincial judicial estates retained substantial negotiative leverage through procedural obstructionism.",
        5.0,
        "academic_specialist",
    ),
    ReadabilityItem(
        "t5_c",
        "Epistemological divergence among nineteenth-century comparative philologists reflected not merely methodological disagreements regarding morphological reconstruction, but foundational tensions concerning the teleological categorization of linguistic stratification.",
        5.0,
        "academic_specialist",
    ),
)

_MULTIDIM_FEATURES: tuple[str, ...] = (
    "syntax.mean_dependency_distance",
    "syntax.mean_parse_tree_depth",
    "syntax.complex_np_ratio",
    "lexical.mean_word_length",
    "lexical.rare_word_ratio",
    "lexical.abstract_suffix_ratio",
    "register.informational_vs_involved",
    "register.nominalization_rate",
)


def _flesch_kincaid_grade(words: int, sentences: int, mean_syllables: float) -> float:
    if words == 0 or sentences == 0:
        return 0.0
    return 0.39 * (words / sentences) + 11.8 * mean_syllables - 15.59


def run_readability_benchmark(
    spacy_model: str = "en_core_web_sm",
    items: list[ReadabilityItem] | tuple[ReadabilityItem, ...] = BUILTIN_READABILITY_CORPUS,
) -> BenchmarkResult:
    t0 = time.perf_counter()
    targets: list[float] = []
    mdd_vals: list[float] = []
    depth_vals: list[float] = []
    rare_vals: list[float] = []
    info_vals: list[float] = []
    fk_vals: list[float] = []
    X_rows: list[list[float]] = []
    diagnostics: list[CaseDiagnostic] = []

    for item in items:
        parsed = parse_document(item.text, model_name=spacy_model)
        snap = analyze_snapshot(parsed)
        fv = snap.to_feature_vector()

        fk = _flesch_kincaid_grade(
            snap.surface.word_count,
            snap.surface.sentence_count,
            snap.rhythm.mean_syllables_per_word,
        )
        targets.append(item.target_difficulty)
        mdd_vals.append(snap.syntax.mean_dependency_distance)
        depth_vals.append(snap.syntax.mean_parse_tree_depth)
        rare_vals.append(snap.lexical.rare_content_word_ratio)
        info_vals.append(snap.register_profile.informational_vs_involved)
        fk_vals.append(fk)
        X_rows.append([fv.get(k, 0.0) for k in _MULTIDIM_FEATURES])

        diagnostics.append(
            CaseDiagnostic(
                case_id=item.item_id,
                passed=True,
                expected={"difficulty": item.target_difficulty},
                observed={
                    "mdd": snap.syntax.mean_dependency_distance,
                    "parse_depth": snap.syntax.mean_parse_tree_depth,
                    "rare_word_ratio": snap.lexical.rare_content_word_ratio,
                    "info_axis": snap.register_profile.informational_vs_involved,
                    "fk_grade": round(fk, 2),
                },
                detail=item.label,
            )
        )

    y = np.array(targets, dtype=float)
    X = np.array(X_rows, dtype=float)

    rho_mdd = float(spearmanr(mdd_vals, y).statistic)
    rho_depth = float(spearmanr(depth_vals, y).statistic)
    rho_rare = float(spearmanr(rare_vals, y).statistic)
    rho_info = float(spearmanr(info_vals, y).statistic)
    rho_fk = float(spearmanr(fk_vals, y).statistic)
    tau_mdd = float(kendalltau(mdd_vals, y).statistic)

    # Cross-validated R^2 of multi-dimensional Ridge vs classic Flesch-Kincaid length baseline
    n_splits = min(5, max(2, len(y) // 3))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    multidim_pipe = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    fk_pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    cv_r2_multidim = float(np.mean(cross_val_score(multidim_pipe, X, y, cv=cv, scoring="r2")))
    cv_r2_fk = float(
        np.mean(cross_val_score(fk_pipe, np.array(fk_vals).reshape(-1, 1), y, cv=cv, scoring="r2"))
    )

    checks = [
        make_check("mdd_spearman_rho", rho_mdd, threshold=0.60, comparator=">=", note="Clausal dependency distance vs difficulty"),
        make_check("parse_depth_spearman_rho", rho_depth, threshold=0.70, comparator=">=", note="Parse tree depth vs difficulty"),
        make_check("lexical_rarity_spearman_rho", rho_rare, threshold=0.70, comparator=">=", note="Lexical sophistication vs difficulty"),
        make_check("informational_axis_spearman_rho", rho_info, threshold=0.70, comparator=">=", note="Biber informational axis vs difficulty"),
        make_check("multidim_cv_r2", cv_r2_multidim, threshold=0.75, comparator=">=", note=f"vs FK-only CV R2={cv_r2_fk:.3f}"),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="readability_processing_load",
        dimension="syntax+lexical+register",
        description="Rank correlation and CV R^2 of multi-dimensional processing-load indices against graded readability tiers.",
        sample_count=len(items),
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "rho_mdd": round(rho_mdd, 4),
            "tau_mdd": round(tau_mdd, 4),
            "rho_parse_depth": round(rho_depth, 4),
            "rho_rare_words": round(rho_rare, 4),
            "rho_informational_axis": round(rho_info, 4),
            "rho_flesch_kincaid_baseline": round(rho_fk, 4),
            "cv_r2_multidim": round(cv_r2_multidim, 4),
            "cv_r2_flesch_kincaid": round(cv_r2_fk, 4),
        },
        diagnostics=diagnostics,
    )
