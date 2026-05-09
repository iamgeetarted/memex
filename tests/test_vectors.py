"""Tests for the TF-IDF vector index and cosine similarity search."""

from __future__ import annotations

import pytest

from memex.models import Note
from memex.vectors import VectorIndex, _tokenize


def _note(id: int, title: str, content: str, tags: list[str] | None = None) -> Note:
    return Note(id=id, title=title, content=content, tags=tags or [],
                created="2026-01-01T00:00:00", updated="2026-01-01T00:00:00")


class TestTokenize:
    def test_lowercases(self):
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_removes_stopwords(self):
        tokens = _tokenize("this is a test")
        assert "this" not in tokens
        assert "is" not in tokens
        assert "test" in tokens

    def test_alphanumeric_only(self):
        tokens = _tokenize("foo-bar baz_qux 123")
        assert "foo" in tokens
        assert "bar" in tokens
        assert "123" in tokens

    def test_empty_string(self):
        assert _tokenize("") == []


class TestVectorIndex:
    def setup_method(self):
        self.notes = [
            _note(1, "Python asyncio patterns",
                  "Use asyncio.TaskGroup for structured concurrency and cancellation"),
            _note(2, "SQL query optimisation",
                  "Add indexes to foreign keys; use EXPLAIN ANALYSE to find slow queries"),
            _note(3, "Git branching strategy",
                  "Use trunk-based development with short-lived feature branches"),
        ]
        self.index = VectorIndex()
        self.index.build(self.notes)

    def test_build_sets_vocab(self):
        assert len(self.index.vocab) > 0

    def test_search_returns_relevant_result(self):
        hits = self.index.search("asyncio concurrency")
        assert len(hits) > 0
        top_id, top_score = hits[0]
        assert top_id == 1
        assert top_score > 0.0

    def test_search_different_topic(self):
        hits = self.index.search("database query performance")
        assert len(hits) > 0
        top_id = hits[0][0]
        assert top_id == 2

    def test_search_empty_corpus(self):
        empty_index = VectorIndex()
        empty_index.build([])
        assert empty_index.search("anything") == []

    def test_search_returns_scores_descending(self):
        hits = self.index.search("python async")
        scores = [s for _, s in hits]
        assert scores == sorted(scores, reverse=True)

    def test_search_top_k_respected(self):
        hits = self.index.search("python", top_k=1)
        assert len(hits) <= 1

    def test_no_match_returns_empty(self):
        # A query that can't match any token
        hits = self.index.search("zzzzzzzzzzzzzzz")
        assert hits == []
