"""Tests for note storage CRUD operations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memex.models import Note
from memex.storage import (
    add_note,
    delete_note,
    get_note,
    load_notes,
    save_notes,
    update_note,
)


@pytest.fixture(autouse=True)
def tmp_data_dir(tmp_path, monkeypatch):
    """Redirect DATA_DIR and _NOTES_FILE to a temp directory for every test."""
    import memex.storage as storage_mod

    monkeypatch.setattr(storage_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage_mod, "_NOTES_FILE", tmp_path / "notes.json")
    yield tmp_path


class TestAddNote:
    def test_creates_note_with_correct_fields(self):
        n = add_note("Test title", "Test content", tags=["py"])
        assert n.id == 1
        assert n.title == "Test title"
        assert n.content == "Test content"
        assert n.tags == ["py"]
        assert n.created is not None
        assert n.updated is not None

    def test_ids_auto_increment(self):
        n1 = add_note("First", "A")
        n2 = add_note("Second", "B")
        assert n2.id == n1.id + 1

    def test_persists_to_disk(self, tmp_data_dir):
        add_note("Persisted", "content")
        raw = json.loads((tmp_data_dir / "notes.json").read_text())
        assert len(raw) == 1
        assert raw[0]["title"] == "Persisted"


class TestGetNote:
    def test_returns_correct_note(self):
        n = add_note("Alpha", "body")
        retrieved = get_note(n.id)
        assert retrieved is not None
        assert retrieved.title == "Alpha"

    def test_returns_none_for_missing_id(self):
        assert get_note(999) is None


class TestDeleteNote:
    def test_removes_existing_note(self):
        n = add_note("ToDelete", "bye")
        assert delete_note(n.id) is True
        assert get_note(n.id) is None

    def test_returns_false_for_missing_id(self):
        assert delete_note(999) is False

    def test_does_not_affect_other_notes(self):
        n1 = add_note("Keep", "stay")
        n2 = add_note("Remove", "go")
        delete_note(n2.id)
        assert get_note(n1.id) is not None


class TestUpdateNote:
    def test_updates_title(self):
        n = add_note("Old title", "body")
        assert update_note(n.id, title="New title") is True
        assert get_note(n.id).title == "New title"

    def test_updates_content(self):
        n = add_note("title", "old body")
        update_note(n.id, content="new body")
        assert get_note(n.id).content == "new body"

    def test_updates_tags(self):
        n = add_note("title", "body", tags=["a"])
        update_note(n.id, tags=["b", "c"])
        assert get_note(n.id).tags == ["b", "c"]

    def test_returns_false_for_missing_id(self):
        assert update_note(999, title="x") is False
