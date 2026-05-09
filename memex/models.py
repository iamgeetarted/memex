"""Core data models for memex."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Note:
    """A single knowledge-base entry."""

    id: int
    title: str
    content: str
    tags: list[str]
    created: str
    updated: str

    @classmethod
    def from_dict(cls, d: dict) -> "Note":
        return cls(
            id=d["id"],
            title=d["title"],
            content=d["content"],
            tags=d.get("tags") or [],
            created=d["created"],
            updated=d["updated"],
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "tags": self.tags,
            "created": self.created,
            "updated": self.updated,
        }

    @property
    def full_text(self) -> str:
        """Title + content + tags combined for indexing."""
        tag_str = " ".join(self.tags)
        return f"{self.title} {self.content} {tag_str}"
