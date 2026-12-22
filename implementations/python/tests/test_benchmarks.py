"""Regression tests for the empirical benchmark harness and dataset loaders."""

from __future__ import annotations

import json

from prose_engine.benchmarks import (
    AVAILABLE_SUITES,
    load_authorship_jsonl,
    load_clear_readability_csv,
    run_benchmark_suite,
)
from prose_engine.benchmarks.__main__ import main as bench_main
from prose_engine.benchmarks.loaders import find_shared_datasets_dir, load_shared_json_dataset


def test_all_seven_empirical_benchmarks_pass():
    report = run_benchmark_suite()
    assert len(report.results) == len(AVAILABLE_SUITES)
    failed = [
        (r.suite_name, [(c.name, c.value, c.threshold) for c in r.checks if not c.passed])
        for r in report.results
        if not r.passed
    ]
    assert report.all_passed, f"Benchmark regression(s): {failed}"

    # Verify both serialization formats work cleanly
    md = report.to_markdown()
    assert "# prose_engine Empirical Benchmark Report" in md
    parsed_json = json.loads(report.to_json())
    assert parsed_json["all_passed"] is True
    assert len(parsed_json["results"]) == len(AVAILABLE_SUITES)


def test_external_clear_csv_and_authorship_jsonl_loaders(tmp_path):
    csv_file = tmp_path / "clear_mini.csv"
    csv_file.write_text(
        "ID,Excerpt,BT_easiness,Category\n"
        '1,"The small dog ran down the path. Sam threw a red ball.",2.5,Fiction\n'
        '2,"The small cat sat on the mat. Tom drank cold milk.",2.2,Fiction\n'
        '3,"Coastal municipalities confront difficult tradeoffs when funding seawalls.",0.0,Nonfiction\n'
        '4,"Modern botanical gardens catalog seed viability across climate zones.",-0.2,Nonfiction\n'
        '5,"The institutionalization of early modern maritime jurisprudence necessitated systematic codification.",-2.5,Academic\n'
        '6,"Epistemological divergence among comparative philologists reflected methodological tensions.",-2.8,Academic\n',
        encoding="utf-8",
    )
    loaded_clear = load_clear_readability_csv(csv_file)
    assert len(loaded_clear) == 6
    assert loaded_clear[0].target_difficulty < loaded_clear[-1].target_difficulty

    jsonl_file = tmp_path / "authorship_mini.jsonl"
    records = [
        {"id": "1", "author": "a", "topic": "t1", "text": "And the gate groaned—yet nobody moved. Still we waited."},
        {"id": "2", "author": "a", "topic": "t2", "text": "And the tide rose—yet the reef stayed quiet. Still we drifted."},
        {"id": "3", "author": "b", "topic": "t1", "text": "The fortification was characterized by systematic reinforcement. Consequently, resilience increased."},
        {"id": "4", "author": "b", "topic": "t2", "text": "The stratification is governed by thermal circulation. Consequently, nutrient gradients vary."},
    ]
    jsonl_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    loaded_auth = load_authorship_jsonl(jsonl_file)
    assert len(loaded_auth) == 4

    report = run_benchmark_suite(
        suites=["readability_processing_load", "adversarial_voice_and_longitudinal"],
        clear_csv=csv_file,
        authorship_jsonl=jsonl_file,
    )
    assert len(report.results) == 2
    assert report.results[0].sample_count == 6


def test_benchmark_module_cli_json_output(tmp_path):
    out_file = tmp_path / "bench.json"
    rc = bench_main(
        [
            "--suite",
            "surface_mechanics",
            "--suite",
            "dialect_fairness_audit",
            "--json",
            "--out",
            str(out_file),
            "--fail-on-regression",
        ]
    )
    assert rc == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert len(payload["results"]) == 2


def test_shared_monorepo_spec_and_datasets_present():
    ds_dir = find_shared_datasets_dir()
    assert ds_dir is not None
    expected_datasets = (
        "surface_mechanics.json",
        "readability_tiers.json",
        "cohesion_passages.json",
        "pronoun_ambiguity.json",
        "register_corpus.json",
        "topic_swap_authorship.json",
        "dialect_fairness.json",
    )
    for fname in expected_datasets:
        rows = load_shared_json_dataset(fname)
        assert len(rows) >= 5

    repo_root = ds_dir.parent.parent
    schemas_dir = repo_root / "spec" / "schemas"
    for schema_name in (
        "writer_goal_profile.schema.json",
        "document_input.schema.json",
        "dimension_snapshot.schema.json",
        "analysis_report.schema.json",
        "writer_profile.schema.json",
        "writer_understanding.schema.json",
        "benchmark_suite_report.schema.json",
    ):
        schema_data = json.loads((schemas_dir / schema_name).read_text(encoding="utf-8"))
        assert schema_data["$schema"] == "https://json-schema.org/draft/2020-12/schema"

