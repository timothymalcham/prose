"""Storage, privacy-by-design, portability, and CLI integration tests."""

from __future__ import annotations

import sqlite3

from prose_engine import (
    DocumentMetadata,
    GoalPresets,
    InMemoryStore,
    ProseEngine,
    SQLiteStore,
)
from prose_engine.cli import main as cli_main

SECRET_SENTENCE = "SUPER_SECRET_UNPUBLISHED_PLOT_TWIST_99412 stood beneath the silver tower."


def test_sqlite_privacy_default_never_persists_raw_text(tmp_path):
    db_file = tmp_path / "writers.sqlite"
    store = SQLiteStore(db_file)
    engine = ProseEngine(store=store)

    engine.create_writer("claire", goal_profile=GoalPresets.ya_fantasy(), store_raw_text=False)
    engine.analyze(
        "claire",
        SECRET_SENTENCE + " She gripped her blade and waited for dawn.",
        metadata=DocumentMetadata(project_id="secret-novel", title="Ch 1"),
    )

    # Inspect raw SQLite database directly to verify zero raw prose leaked to disk
    conn = sqlite3.connect(db_file)
    rows = conn.execute("SELECT payload_json FROM writer_profiles").fetchall()
    conn.close()
    assert len(rows) == 1
    assert "SUPER_SECRET_UNPUBLISHED_PLOT_TWIST_99412" not in rows[0][0]

    # Export JSON also contains no raw text
    exported = engine.export_writer_json("claire")
    assert "SUPER_SECRET_UNPUBLISHED_PLOT_TWIST_99412" not in exported

    # Re-open from a fresh ProseEngine instance and verify round-trip + import
    engine2 = ProseEngine(store=SQLiteStore(db_file))
    loaded = engine2.get_profile("claire")
    assert loaded is not None
    assert len(loaded.documents) == 1
    assert loaded.documents[0].raw_text is None

    # Import into an InMemoryStore
    mem_engine = ProseEngine(store=InMemoryStore())
    imported = mem_engine.import_writer_json(exported)
    assert imported.writer_id == "claire"
    assert len(imported.documents) == 1


def test_opt_in_raw_text_and_project_erasure(tmp_path):
    db_file = tmp_path / "optin.sqlite"
    engine = ProseEngine(store=SQLiteStore(db_file))
    engine.create_writer("sam", goal_profile=GoalPresets.personal_essay(), store_raw_text=True)

    engine.analyze("sam", "Project one draft with clear sentences.", metadata=DocumentMetadata(project_id="proj-a"))
    engine.analyze("sam", "Project two draft with steady cadence.", metadata=DocumentMetadata(project_id="proj-b"))

    profile = engine.get_profile("sam")
    assert profile is not None
    assert len(profile.documents) == 2
    assert profile.documents[0].raw_text is not None

    # Erase project A only
    removed = engine.delete_project("sam", "proj-a")
    assert removed == 1
    profile_after = engine.get_profile("sam")
    assert profile_after is not None
    assert len(profile_after.documents) == 1
    assert profile_after.documents[0].metadata.project_id == "proj-b"

    # Full writer erasure
    assert engine.delete_writer("sam") is True
    assert engine.get_profile("sam") is None


def test_cli_end_to_end(tmp_path, capsys):
    db_file = tmp_path / "cli.sqlite"
    sample_file = tmp_path / "chapter1.txt"
    sample_file.write_text(
        "Mira stepped through the archway. Cold air bit her cheeks. "
        "\"We should not be here,\" she whispered.",
        encoding="utf-8",
    )

    rc1 = cli_main(["--db", str(db_file), "init-writer", "mira", "--goal", "YA fantasy novel"])
    assert rc1 == 0
    rc2 = cli_main(["--db", str(db_file), "analyze", str(sample_file), "--writer", "mira"])
    assert rc2 == 0
    rc3 = cli_main(["--db", str(db_file), "understand", "mira", "--json"])
    assert rc3 == 0

    captured = capsys.readouterr().out
    assert "mira" in captured
