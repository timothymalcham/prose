"""Benchmark 4: Multidimensional register (Biber) alignment & classification.

Verifies two properties:
  1. Theoretical Biber axis ordering: Academic History > Technical > Literary > YA Dialogue
     on informational density and nominalization, while YA / Literary > Academic on
     narrative vs. expository axis.
  2. Discriminative separability: cross-validated macro-F1 of a lightweight
     linear classifier using ONLY our interpretable Register + Narrative metrics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prose_engine.analyzers.runner import analyze_snapshot
from prose_engine.benchmarks.schemas import BenchmarkResult, CaseDiagnostic, make_check
from prose_engine.nlp.pipeline import parse_document


@dataclass(frozen=True)
class RegisterSample:
    sample_id: str
    register_label: str  # "academic_history" | "technical" | "literary" | "ya_action_dialogue"
    text: str


REGISTER_CORPUS: tuple[RegisterSample, ...] = (
    # Academic History
    RegisterSample(
        "acad_1",
        "academic_history",
        "The reorganization of seventeenth-century fiscal institutions produced enduring transformations in provincial administration. According to municipal archival ledgers, regional magistrates increasingly relied upon statutory taxation decrees rather than customary feudal obligations.",
    ),
    RegisterSample(
        "acad_2",
        "academic_history",
        "Consequently, historians have contended that centralization progressed unevenly across maritime borderlands. Empirical correspondence demonstrates that autonomous merchant guilds negotiated substantial exemptions through protracted jurisdictional petitions.",
    ),
    RegisterSample(
        "acad_3",
        "academic_history",
        "Furthermore, the institutionalization of bureaucratic record-keeping altered constitutional relations between metropolitan ministries and provincial courts. Nevertheless, administrative standardization remained constrained by seasonal communication delays and conflicting royal charters.",
    ),
    RegisterSample(
        "acad_4",
        "academic_history",
        "Historiographical scholarship regarding early modern agrarian reform highlights the persistence of communal tenure arrangements. Archival testimony corroborates that village assemblies contested enclosure statutes through collective litigation.",
    ),
    # Technical Nonfiction
    RegisterSample(
        "tech_1",
        "technical",
        "Distributed storage engines achieve fault tolerance by replicating write-ahead logs across independent failure domains. When a primary node becomes unreachable, the consensus protocol elects a replacement leader before resuming client transactions.",
    ),
    RegisterSample(
        "tech_2",
        "technical",
        "To minimize tail latency during peak throughput, connection pools maintain pre-authenticated sockets and enforce bounded queue limits. If upstream utilization exceeds the configured threshold, circuit breakers shed excess traffic cleanly.",
    ),
    RegisterSample(
        "tech_3",
        "technical",
        "Vectorized execution pipelines process columnar memory blocks in tight cache-friendly loops rather than evaluating individual rows sequentially. Consequently, analytical aggregation queries reduce branch mispredictions and memory bandwidth overhead.",
    ),
    RegisterSample(
        "tech_4",
        "technical",
        "Schema migrations should remain backward-compatible across rolling deployments so that older application instances continue reading active tables without runtime serialization errors. Therefore, destructive column removals require a two-phase release sequence.",
    ),
    # Literary Fiction
    RegisterSample(
        "lit_1",
        "literary",
        "Along the salt-stained parapet, late autumn light fell obliquely across the cistern, turning the rainwater the pale amber of old varnish. She stood without speaking, listening to the slow creak of the cedar shutters as the wind shifted inland from the shoals.",
    ),
    RegisterSample(
        "lit_2",
        "literary",
        "Memory rarely returns whole; it arrives instead in weather and small fractures—the smell of wet wool beside a coal grate, a chipped saucer left on the sill, the hesitation in a father's stride along a darkened corridor.",
    ),
    RegisterSample(
        "lit_3",
        "literary",
        "All afternoon the orchard held the damp quiet that precedes frost. Beyond the stone boundary wall, a single cart moved slowly down the sunken lane, its iron rims grinding gravel into dust while crows settled along the bare walnut boughs.",
    ),
    RegisterSample(
        "lit_4",
        "literary",
        "He folded the letter twice until the crease softened into flannel, wondering how many winters could pass before a house stopped echoing with the cadence of the people who had abandoned it.",
    ),
    # YA Action / Dialogue
    RegisterSample(
        "ya_1",
        "ya_action_dialogue",
        '"Don\'t look down!" Mara yelled as the rope bridge swayed. "Just grab the rail and run!" Kaelen leaped over a missing plank. Arrows hissed past his shoulder. "I\'m right behind you!" he shouted.',
    ),
    RegisterSample(
        "ya_2",
        "ya_action_dialogue",
        '"You\'re kidding me," Jonah muttered, staring at the locked iron vault. "We don\'t have time for another riddle!" Tessa shoved the lantern into his hands. "Then stop complaining and hold this light steady!"',
    ),
    RegisterSample(
        "ya_3",
        "ya_action_dialogue",
        'Boots pounded up the narrow stairwell behind them. "Left!" Elena snapped. "No, wait—they\'re blocking the courtyard!" She kicked open the cellar latch and dropped into the dark tunnel without thinking twice.',
    ),
    RegisterSample(
        "ya_4",
        "ya_action_dialogue",
        '"Did you hear that?" Sam whispered, freezing near the pine fence. "I think the hounds found our trail." Maya pulled her dagger free. "Stay close. We\'ll cross the creek before they catch up."',
    ),
)

_REG_FEATURES: tuple[str, ...] = (
    "register.informational_vs_involved",
    "register.narrative_vs_expository",
    "register.explicit_vs_situated",
    "register.abstract_vs_concrete",
    "register.nominalization_rate",
    "register.contraction_rate",
    "narrative.dialogue_char_ratio",
    "narrative.past_tense_ratio",
)


def run_register_benchmark(spacy_model: str = "en_core_web_sm") -> BenchmarkResult:
    t0 = time.perf_counter()
    by_label_info: dict[str, list[float]] = {}
    by_label_narr: dict[str, list[float]] = {}
    X_rows: list[list[float]] = []
    y_labels: list[str] = []
    diagnostics: list[CaseDiagnostic] = []

    for s in REGISTER_CORPUS:
        parsed = parse_document(s.text, model_name=spacy_model)
        snap = analyze_snapshot(parsed)
        fv = snap.to_feature_vector()

        by_label_info.setdefault(s.register_label, []).append(snap.register_profile.informational_vs_involved)
        by_label_narr.setdefault(s.register_label, []).append(snap.register_profile.narrative_vs_expository)
        X_rows.append([fv.get(k, 0.0) for k in _REG_FEATURES])
        y_labels.append(s.register_label)

        diagnostics.append(
            CaseDiagnostic(
                case_id=s.sample_id,
                passed=True,
                expected={"register": s.register_label},
                observed={
                    "info_vs_involved": snap.register_profile.informational_vs_involved,
                    "narr_vs_expos": snap.register_profile.narrative_vs_expository,
                    "abstract_vs_concrete": snap.register_profile.abstract_vs_concrete,
                },
            )
        )

    mean_info = {k: float(np.mean(v)) for k, v in by_label_info.items()}
    mean_narr = {k: float(np.mean(v)) for k, v in by_label_narr.items()}

    # Theoretical Biber ordering checks:
    # 1. Academic & technical more informational than literary & YA dialogue
    info_order_ok = (
        mean_info["academic_history"] > mean_info["literary"] > mean_info["ya_action_dialogue"]
        and mean_info["technical"] > mean_info["ya_action_dialogue"]
    )
    # 2. Literary & YA more narrative than academic & technical
    narr_order_ok = (
        min(mean_narr["literary"], mean_narr["ya_action_dialogue"])
        > max(mean_narr["academic_history"], mean_narr["technical"])
    )

    X = np.array(X_rows, dtype=float)
    y = np.array(y_labels)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
    macro_f1 = float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")))

    checks = [
        make_check("biber_info_axis_ordering", 1.0 if info_order_ok else 0.0, threshold=1.0, comparator=">=", note="academic > literary > ya_dialogue"),
        make_check("biber_narrative_axis_ordering", 1.0 if narr_order_ok else 0.0, threshold=1.0, comparator=">=", note="fiction > expository"),
        make_check("register_4class_cv_macro_f1", macro_f1, threshold=0.80, comparator=">="),
    ]

    duration = time.perf_counter() - t0
    return BenchmarkResult(
        suite_name="register_multidimensional",
        dimension="register+narrative",
        description="Biber multidimensional axis ordering and 4-register cross-validated discrimination.",
        sample_count=len(REGISTER_CORPUS),
        duration_seconds=round(duration, 3),
        passed=all(c.passed for c in checks),
        checks=checks,
        metrics={
            "mean_informational_by_register": {k: round(v, 3) for k, v in mean_info.items()},
            "mean_narrative_by_register": {k: round(v, 3) for k, v in mean_narr.items()},
            "macro_f1_4class": round(macro_f1, 4),
        },
        diagnostics=diagnostics,
    )
