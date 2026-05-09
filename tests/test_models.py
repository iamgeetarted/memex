"""Tests for the Note model."""

from __future__ import annotations

import pytest

from memex.models import Note


def _make_note(**kwargs) -> Note:
    defaults = dict(
        id=1,
        title="Test",
        content="Some content here",
        tags=["tag1"],
        created="2026-01-01T12:00:00",
        updated="2026-01-02T09:00:00",
    )
    defaults.update(kwargs)
    return Note(**defaults)


class TestNoteRoundtrip:
    def test_to_dict_and_back(self):
        n = _make_note()
        d = n.to_dict()
        n2 = Note.from_dict(d)
        assert n.id == n2.id
        assert n.title == n2.title
        assert n.content == n2.content
        assert n.tags == n2.tags
        assert n.created == n2.created
        assert n.updated == n2.updated

    def test_to_dict_keys(self):
        d = _make_note().to_dict()
        assert set(d.keys()) == {"id", "title", "content", "tags", "created", "updated"}

    def test_from_dict_missing_tags_defaults_empty(self):
        d = {"id": 1, "title": "T", "content": "C", "created": "now", "updated": "now"}
        n = Note.from_dict(d)
        assert n.tags == []


class TestNoteFullText:
    def test_full_text_includes_title(self):
        n = _make_note(title="Python asyncio")
        assert "Python asyncio" in n.full_text

    def test_full_text_includes_content(self):
        n = _make_note(content="Use TaskGroup for structured concurrency")
        assert "TaskGroup" in n.full_text

    def test_full_text_includes_tags(self):
        n = _make_note(tags=["python", "async"])
        assert "python" in n.full_text
        assert "async" in n.full_text

    def test_full_text_empty_tags(self):
        n = _make_note(tags=[])
        assert n.full_text.strip() != ""


class TestNoteEquality:
    def test_same_id_different_title(self):
        n1 = _make_note(title="A")
        n2 = _make_note(title="B")
        assert n1.id == n2.id
        assert n1.title != n2.title

    def test_from_dict_preserves_id(self):
        n = _make_note(id=42)
        assert Note.from_dict(n.to_dict()).id == 42
