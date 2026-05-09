"""Persist notes to ~/.memex/notes.json."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .models import Note

DATA_DIR = Path.home() / ".memex"
_NOTES_FILE = DATA_DIR / "notes.json"


def _ensure() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not _NOTES_FILE.exists():
        _NOTES_FILE.write_text("[]")


def load_notes() -> list[Note]:
    """Return all notes from disk."""
    _ensure()
    raw: list[dict] = json.loads(_NOTES_FILE.read_text())
    return [Note.from_dict(d) for d in raw]


def save_notes(notes: list[Note]) -> None:
    """Persist notes list to disk."""
    _NOTES_FILE.write_text(json.dumps([n.to_dict() for n in notes], indent=2))


def add_note(title: str, content: str, tags: list[str] | None = None) -> Note:
    """Create and persist a new note; returns it."""
    notes = load_notes()
    now = datetime.now().isoformat(timespec="seconds")
    note = Note(
        id=max((n.id for n in notes), default=0) + 1,
        title=title,
        content=content,
        tags=tags or [],
        created=now,
        updated=now,
    )
    notes.append(note)
    save_notes(notes)
    return note


def get_note(note_id: int) -> Note | None:
    """Return a note by ID or None if not found."""
    for n in load_notes():
        if n.id == note_id:
            return n
    return None


def delete_note(note_id: int) -> bool:
    """Delete a note by ID; returns True if removed."""
    notes = load_notes()
    before = len(notes)
    notes = [n for n in notes if n.id != note_id]
    save_notes(notes)
    return len(notes) < before


def update_note(
    note_id: int,
    title: str | None = None,
    content: str | None = None,
    tags: list[str] | None = None,
) -> bool:
    """Update fields on a note; returns True if found."""
    notes = load_notes()
    for n in notes:
        if n.id == note_id:
            if title is not None:
                n.title = title
            if content is not None:
                n.content = content
            if tags is not None:
                n.tags = tags
            n.updated = datetime.now().isoformat(timespec="seconds")
            save_notes(notes)
            return True
    return False
