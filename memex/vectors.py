"""TF-IDF vector index with cosine similarity for semantic note search.

No heavy dependencies — only numpy and the standard library.
The index is rebuilt in-memory on each call; suitable for knowledge
bases up to ~10 000 notes before memory becomes a concern.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .models import Note

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Common English stop-words that carry little semantic weight
_STOPWORDS = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would could should may might must shall can need dare ought "
    "i me my we our you your he she it its they them their this that "
    "these those to of in on at by for with from as into through "
    "and or but not so yet both either neither nor while because "
    "if when where how what who whom whose which than then".split()
)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stop-words removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _build_vocab(token_lists: list[list[str]]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for tokens in token_lists:
        for t in tokens:
            if t not in vocab:
                vocab[t] = len(vocab)
    return vocab


def _tfidf(
    tokens: list[str],
    vocab: dict[str, int],
    idf: np.ndarray,
) -> np.ndarray:
    """Return a unit-length TF-IDF vector for *tokens*."""
    vec = np.zeros(len(vocab), dtype=np.float32)
    if not tokens:
        return vec
    n = len(tokens)
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    for t, cnt in counts.items():
        if t in vocab:
            vec[vocab[t]] = (cnt / n) * idf[vocab[t]]
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class VectorIndex:
    """In-memory TF-IDF index over a collection of notes."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)
        self._vectors: list[np.ndarray] = []
        self._ids: list[int] = []

    def build(self, notes: list[Note]) -> None:
        """Fit the index to *notes*; replaces any previous state."""
        if not notes:
            return
        token_lists = [_tokenize(n.full_text) for n in notes]
        self.vocab = _build_vocab(token_lists)
        n_terms = len(self.vocab)
        N = len(notes)

        # Smooth IDF: log((N+1) / (df+1)) + 1  (sklearn convention)
        df = np.zeros(n_terms, dtype=np.float32)
        for tokens in token_lists:
            for t in set(tokens):
                if t in self.vocab:
                    df[self.vocab[t]] += 1.0
        self.idf = np.log((N + 1.0) / (df + 1.0)) + 1.0

        self._vectors = [_tfidf(tl, self.vocab, self.idf) for tl in token_lists]
        self._ids = [n.id for n in notes]

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return up to *top_k* (note_id, score) pairs, descending by relevance."""
        if not self.vocab or not self._vectors:
            return []
        q_tokens = _tokenize(query)
        q_vec = _tfidf(q_tokens, self.vocab, self.idf)
        scores = [
            (nid, float(np.dot(q_vec, vec)))
            for nid, vec in zip(self._ids, self._vectors)
        ]
        scores.sort(key=lambda x: -x[1])
        return [(nid, score) for nid, score in scores[:top_k] if score > 0.0]
