"""Pluggable storage interface for privacy-preserving writer profiles."""

from __future__ import annotations

from abc import ABC, abstractmethod

from prose_engine.models.profile import WriterProfile


class ProfileStore(ABC):
    """Abstract persistence contract so host apps can plug in any backend
    (SQLite, PostgreSQL, S3, local JSON files, or stateless in-memory dicts).

    Enforces strict writer isolation, project-level erasure, and full data
    portability export/import.
    """

    @abstractmethod
    def get_profile(self, writer_id: str) -> WriterProfile | None:
        """Retrieve a writer's profile, or None if not found."""

    @abstractmethod
    def save_profile(self, profile: WriterProfile) -> None:
        """Create or update a writer's profile."""

    @abstractmethod
    def delete_profile(self, writer_id: str) -> bool:
        """Permanently erase all data for a writer. Returns True if existed."""

    @abstractmethod
    def delete_project(self, writer_id: str, project_id: str) -> int:
        """Erase all analyzed document records for a specific project.

        Returns the number of removed document records.
        """

    @abstractmethod
    def list_writers(self) -> list[str]:
        """Return IDs of all stored writers."""

    def export_writer_json(self, writer_id: str) -> str:
        """Export a writer's entire profile as portable JSON."""
        profile = self.get_profile(writer_id)
        if profile is None:
            raise KeyError(f"Writer '{writer_id}' not found.")
        return profile.model_dump_json(indent=2)

    def import_writer_json(self, raw_json: str) -> WriterProfile:
        """Import a writer profile from portable JSON and persist it."""
        profile = WriterProfile.model_validate_json(raw_json)
        self.save_profile(profile)
        return profile
