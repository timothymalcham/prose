"""Privacy-first local SQLite ProfileStore."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from prose_engine.models.profile import WriterProfile
from prose_engine.storage.base import ProfileStore

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS writer_profiles (
    writer_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""


class SQLiteStore(ProfileStore):
    """Zero-dependency local SQLite persistence for writer profiles.

    Stores each writer strictly isolated by writer_id. Respects the profile's
    `store_raw_text=False` default so unpublished prose is never written to
    disk unless the user explicitly opts in.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Keep a persistent connection for :memory:, or open per-operation for files
        self._memory_conn: sqlite3.Connection | None = (
            sqlite3.connect(":memory:") if self.db_path == ":memory:" else None
        )
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        finally:
            if self._memory_conn is None:
                conn.close()

    def get_profile(self, writer_id: str) -> WriterProfile | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM writer_profiles WHERE writer_id = ?",
                (writer_id,),
            ).fetchone()
            if row is None:
                return None
            return WriterProfile.model_validate_json(row[0])
        finally:
            if self._memory_conn is None:
                conn.close()

    def save_profile(self, profile: WriterProfile) -> None:
        # Enforce privacy guarantee: strip any stray raw_text if store_raw_text is False
        to_save = profile.model_copy(deep=True)
        if not to_save.store_raw_text:
            for doc in to_save.documents:
                doc.raw_text = None

        payload = to_save.model_dump_json()
        updated = to_save.updated_at.isoformat()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO writer_profiles (writer_id, schema_version, updated_at, payload_json)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(writer_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (to_save.writer_id, updated, payload),
            )
            conn.commit()
        finally:
            if self._memory_conn is None:
                conn.close()

    def delete_profile(self, writer_id: str) -> bool:
        conn = self._connect()
        try:
            cur = conn.execute(
                "DELETE FROM writer_profiles WHERE writer_id = ?",
                (writer_id,),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            if self._memory_conn is None:
                conn.close()

    def delete_project(self, writer_id: str, project_id: str) -> int:
        profile = self.get_profile(writer_id)
        if profile is None:
            return 0
        before = len(profile.documents)
        profile.documents = [d for d in profile.documents if d.metadata.project_id != project_id]
        removed = before - len(profile.documents)
        if removed:
            profile.updated_at = datetime.now(UTC)
            self.save_profile(profile)
        return removed

    def list_writers(self) -> list[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT writer_id FROM writer_profiles ORDER BY writer_id").fetchall()
            return [r[0] for r in rows]
        finally:
            if self._memory_conn is None:
                conn.close()

    def close(self) -> None:
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None
