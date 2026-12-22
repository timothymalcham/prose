"""Command-line interface for quick prose analysis and profile inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from prose_engine.benchmarks.runner import AVAILABLE_SUITES, run_benchmark_suite
from prose_engine.engine import ProseEngine
from prose_engine.models.document import DocumentMetadata
from prose_engine.models.goals import TextFunction
from prose_engine.storage.sqlite import SQLiteStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prose-engine",
        description="Voice-preserving, non-generative prose analysis instrument panel.",
    )
    parser.add_argument(
        "--db",
        default="prose_profiles.sqlite",
        help="Path to local SQLite profile store (default: prose_profiles.sqlite).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-writer", help="Create a writer profile from a goal description.")
    p_init.add_argument("writer_id")
    p_init.add_argument("--goal", required=True, help="Natural-language goal description.")
    p_init.add_argument("--store-raw-text", action="store_true")

    p_analyze = sub.add_parser("analyze", help="Analyze a text file.")
    p_analyze.add_argument("file", type=Path)
    p_analyze.add_argument("--writer", default=None, help="Writer ID (if omitted, runs stateless).")
    p_analyze.add_argument("--goal", default=None, help="Goal description for stateless runs.")
    p_analyze.add_argument("--project", default="default")
    p_analyze.add_argument(
        "--function",
        default="general",
        choices=[tf.value for tf in TextFunction],
    )
    p_analyze.add_argument("--json", action="store_true", dest="as_json")

    p_under = sub.add_parser("understand", help="Inspect what the engine has learned about a writer.")
    p_under.add_argument("writer_id")
    p_under.add_argument("--json", action="store_true", dest="as_json")

    p_bench = sub.add_parser("benchmark", help="Run the empirical dimension & fairness benchmark harness.")
    p_bench.add_argument("--suite", action="append", choices=list(AVAILABLE_SUITES))
    p_bench.add_argument("--clear-csv", type=Path, default=None)
    p_bench.add_argument("--authorship-jsonl", type=Path, default=None)
    p_bench.add_argument("--json", action="store_true", dest="as_json")
    p_bench.add_argument("--out", type=Path, default=None)
    p_bench.add_argument("--fail-on-regression", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    store = SQLiteStore(args.db)
    engine = ProseEngine(store=store)

    if args.command == "init-writer":
        profile = engine.create_writer(
            args.writer_id,
            goal_profile=args.goal,
            store_raw_text=args.store_raw_text,
            overwrite=True,
        )
        print(f"Created writer '{profile.writer_id}' -> {profile.goal_profile.label} ({profile.goal_profile.genre.value})")
        return 0

    if args.command == "analyze":
        text = args.file.read_text(encoding="utf-8")
        meta = DocumentMetadata(
            project_id=args.project,
            title=args.file.stem,
            text_function=TextFunction(args.function),
        )
        if args.writer:
            report = engine.analyze(args.writer, text, metadata=meta)
        else:
            report = engine.analyze_stateless(text, goal_profile=args.goal, metadata=meta)

        if args.as_json:
            print(report.to_json())
        else:
            snap = report.hierarchy.document
            print(f"Document: {report.metadata.title or report.document_id} ({snap.surface.word_count} words, {snap.surface.sentence_count} sentences)")
            print(f"Goal: {report.effective_goal.label} | Dialect: {report.effective_goal.dialect.value}")
            print(f"Syntax: median {snap.syntax.median_sentence_length:.1f} words, MDD {snap.syntax.mean_dependency_distance:.2f}, fragments {snap.syntax.fragment_count}")
            print(f"Register: info/involved {snap.register_profile.informational_vs_involved:+.2f}, narr/expos {snap.register_profile.narrative_vs_expository:+.2f}")
            print(f"\nObservations ({len(report.observations)}):")
            for obs in report.observations:
                tag = f"[{obs.evidence_class.value} | {obs.intentionality.value} | conf={obs.confidence:.2f}]"
                print(f"  - {obs.title} {tag}")
                print(f"    {obs.summary}")
        return 0

    if args.command == "understand":
        u = engine.get_writer_understanding(args.writer_id)
        if args.as_json:
            print(u.to_json())
        else:
            print(u.narrative_summary)
            if u.stylistic_modes:
                print("\nStylistic Modes:")
                for m in u.stylistic_modes:
                    print(f"  - {m.label}: {len(m.document_ids)} texts ({json.dumps(m.distinguishing_features)})")
        return 0

    if args.command == "benchmark":
        report = run_benchmark_suite(
            suites=args.suite,
            clear_csv=args.clear_csv,
            authorship_jsonl=args.authorship_jsonl,
        )
        rendered = report.to_json() if args.as_json else report.to_markdown()
        if args.out is not None:
            args.out.write_text(rendered, encoding="utf-8")
        else:
            print(rendered)
        if args.fail_on_regression and not report.all_passed:
            return 1
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
