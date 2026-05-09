# memex

**Personal knowledge base for the terminal — semantic search with numpy vectors and AI Q&A powered by Claude.**

Store notes, find them by meaning (not just keyword), and ask natural-language questions answered directly from your knowledge base. No cloud, no accounts — everything lives in `~/.memex/notes.json`.

---

## Breakthrough techniques

| Technique | Where |
|---|---|
| **Semantic vector search** | `vectors.py` — TF-IDF vectorisation with stop-word removal, numpy dot-product cosine similarity, no heavy ML deps |
| **LLM integration** | `qa.py` — retrieval-augmented generation: relevant notes are surfaced by the vector index, then Claude Haiku streams a grounded answer token-by-token |

The two techniques compose naturally: `memex search` retrieves notes by vector similarity, and `memex ask` pipelines those same retrieved notes as context into a streaming Claude prompt.

---

## Install

```bash
git clone https://github.com/iamgeetarted/memex.git
cd memex
pip install -e .
```

For AI Q&A (`memex ask`), set your Anthropic key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Usage

### Add notes

```bash
# Inline content
memex add "Python async patterns" \
  --content "Use asyncio.TaskGroup for structured concurrency. httpx.AsyncClient with async with for HTTP." \
  --tags python,async

# Pipe from a file
memex add "SSH hardening" --tags ops,security < docs/ssh-notes.md

# Interactive (Ctrl-D to finish)
memex add "Meeting notes 2026-05-09"
```

### List notes

```bash
memex list                   # all notes — Rich table
memex list --tag python      # filter by tag
memex list --format json     # JSON array
```

```
╭─ memex  [4 notes] ────────────────────────────────────────────────────────╮
│  ID  Title                          Tags              Updated             │
│   1  Python async patterns          python, async     2026-05-09          │
│   2  SSH hardening                  ops, security     2026-05-09          │
│   3  Git branching strategy         git, workflow     2026-05-08          │
│   4  SQL query optimisation         sql, perf         2026-05-07          │
╰────────────────────────────────────────────────────────────────────────────╯
```

### Show a note

```bash
memex show 1
```

```
╭─ Python async patterns  #python  #async  #1 ──────────────────────────────╮
│ Use asyncio.TaskGroup for structured concurrency. httpx.AsyncClient with   │
│ async with for HTTP.                                                        │
╰─────────────────────── 2026-05-09T10:32:00 ────────────────────────────────╯
```

### Semantic search

`memex search` vectorises your query and all notes with TF-IDF, then ranks by cosine similarity — no exact keyword match required.

```bash
memex search "asyncio event loop best practices"
memex search "how to harden a Linux server" --top 3
```

```
──────────────────── Search: "asyncio event loop best practices" ────────────────────
╭─ Python async patterns  #python  #async  #1 ──────────────────────────────────────╮
│ Use asyncio.TaskGroup for structured concurrency. httpx.AsyncClient...             │
╰────────────────────────────────────────────────────────────────────────────────────╯
  relevance: 84%

╭─ Git branching strategy  #git  #workflow  #3 ─────────────────────────────────────╮
│ Use trunk-based development with short-lived feature branches...                   │
╰────────────────────────────────────────────────────────────────────────────────────╯
  relevance: 12%
```

### AI Q&A (RAG)

`memex ask` runs vector search to find the most relevant notes, then streams a Claude Haiku answer grounded in that context.

```bash
export ANTHROPIC_API_KEY=sk-ant-...
memex ask "how do I retry async HTTP requests with exponential back-off?"
memex ask "what SSH settings should I change on a new server?" --top 8
```

```
──────────── memex · relevant: #1, #2 ──────────────
Based on your notes, for retrying async HTTP requests use httpx with
tenacity or implement a simple retry loop inside an asyncio.TaskGroup.
The key pattern is:

  async def fetch_with_retry(url, retries=3):
      for attempt in range(retries):
          try:
              async with httpx.AsyncClient() as client:
                  return await client.get(url)
          except httpx.HTTPError:
              await asyncio.sleep(2 ** attempt)
      raise RuntimeError("all retries exhausted")
```

### Edit and delete

```bash
memex edit 1 --title "Python async cookbook"
memex edit 2 --tags ops,linux,security
memex edit 3 --content "Updated content..."
memex delete 4
```

### Export

```bash
# Markdown (default)
memex export > knowledge.md
memex export --output backup.md

# JSON
memex export --format json > backup.json
memex export --format json --output backup.json
```

---

## How semantic search works

`vectors.py` implements a lightweight TF-IDF pipeline:

1. **Tokenise** — lowercase, strip stop-words (150 common English words)
2. **Vocabulary** — build a term→index mapping over the full corpus
3. **IDF** — compute `log((N+1)/(df+1)) + 1` for each term (sklearn-style smooth IDF)
4. **TF-IDF vector** — for each document: `tf × idf`, then L2-normalise to unit length
5. **Cosine similarity** — `np.dot(query_vec, doc_vec)` (fast since both are unit vectors)

No `scikit-learn`, no `transformers`, no native extensions — only `numpy` and the standard library.

---

## Architecture

```
memex/
  __init__.py    — version
  models.py      — Note dataclass with from_dict / to_dict / full_text
  storage.py     — CRUD operations, persists to ~/.memex/notes.json
  vectors.py     — TF-IDF vectoriser + VectorIndex (numpy cosine similarity)
  qa.py          — RAG pipeline: vector retrieval → Claude Haiku streaming answer
  cli.py         — argparse entry point (add/list/show/search/ask/edit/delete/export)
```

---

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

```
tests/test_models.py::TestNoteRoundtrip::test_to_dict_and_back PASSED
tests/test_models.py::TestNoteFullText::test_full_text_includes_title PASSED
tests/test_storage.py::TestAddNote::test_creates_note_with_correct_fields PASSED
tests/test_storage.py::TestDeleteNote::test_removes_existing_note PASSED
tests/test_vectors.py::TestVectorIndex::test_search_returns_relevant_result PASSED
... (16 tests)
```

---

## Data

Notes are stored in `~/.memex/notes.json`. No cloud, no sync, no accounts.

---

## License

MIT
