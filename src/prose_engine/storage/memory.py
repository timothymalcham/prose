"""In-memory ProfileStore with JSON file load/save helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from prose_engine.models.profile import WriterProfile
from prose_engine.storage.base import ProfileStore


class InMemoryStore(ProfileStore):
    """Fast in-memory profile store ideal for stateless services, tests, or
    host apps that serialize WriterProfile JSON into their own database.
    """

    def __init__(self) -> None:
        self._profiles: dict[str, WriterProfile] = {}

    def get_profile(self, writer_id: str) -> WriterProfile | None:
        profile = self._profiles.get(writer_id)
        return profile.model_copy(deep=True) if profile is not None else None

    def save_profile(self, profile: WriterProfile) -> None:
        self._profiles[profile.writer_id] = profile.model_copy(deep=True)

    def delete_profile(self, writer_id: str) -> bool:
        return self._profiles.pop(writer_id, None) is not None

    def delete_project(self, writer_id: str, project_id: str) -> int:
        profile = self._profiles.get(writer_id)
        if profile is None:
            return 0
        before = len(profile.documents)
        profile.documents = [d for d in profile.documents if d.metadata.project_id != project_id]
        removed = before - len(profile.documents)
        if removed:
            profile.updated_at = datetime.now(UTC)
        return removed

    def list_writers(self) -> list[str]:
        return sorted(self._profiles.keys())

    def dump_to_file(self, writer_id: str, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(self.export_writer_json(writer_id), encoding="utf-8")
        return target

    def load_from_file(self, path: str | Path) -> WriterProfile:
        raw = Path(path).read_text(encoding="utf-8")
        return self.import_writer_json(raw)
