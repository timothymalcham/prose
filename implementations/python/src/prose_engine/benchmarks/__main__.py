"""Module entrypoint: `python -m prose_engine.benchmarks`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from prose_engine.benchmarks.runner import AVAILABLE_SUITES, run_benchmark_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m prose_engine.benchmarks",
        description="Run prose_engine empirical dimension, adversarial confound, and fairness benchmarks.",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=list(AVAILABLE_SUITES),
        help="Run one or more specific suites (default: all suites).",
    )
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--clear-csv", type=Path, default=None, help="Optional CLEAR readability corpus CSV.")
    parser.add_argument("--clear-limit", type=int, default=200)
    parser.add_argument("--authorship-jsonl", type=Path, default=None, help="Optional cross-topic authorship JSONL.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write report.")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any benchmark threshold fails.",
    )
    args = parser.parse_args(argv)

    report = run_benchmark_suite(
        suites=args.suite,
        spacy_model=args.spacy_model,
        clear_csv=args.clear_csv,
        clear_limit=args.clear_limit,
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


if __name__ == "__main__":
    sys.exit(main())
