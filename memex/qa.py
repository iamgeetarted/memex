"""AI-powered Q&A against the knowledge base using Claude (streaming)."""

from __future__ import annotations

import os
import sys

from .models import Note
from .storage import load_notes
from .vectors import VectorIndex


def ask(question: str, top_k: int = 5, model: str = "claude-haiku-4-5-20251001") -> None:
    """Find the most relevant notes then stream a Claude answer to stdout.

    Requires ANTHROPIC_API_KEY in the environment.
    """
    try:
        import anthropic
    except ImportError:
        print("pip install anthropic  # required for 'memex ask'", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "ANTHROPIC_API_KEY is not set.\n"
            "Export it with: export ANTHROPIC_API_KEY=sk-ant-...",
            file=sys.stderr,
        )
        sys.exit(1)

    notes = load_notes()
    if not notes:
        print("Your knowledge base is empty. Add notes with: memex add")
        return

    index = VectorIndex()
    index.build(notes)
    hits = index.search(question, top_k=top_k)

    if hits:
        note_map = {n.id: n for n in notes}
        context_notes: list[Note] = [note_map[nid] for nid, _ in hits if nid in note_map]
    else:
        context_notes = notes[:top_k]

    context = "\n\n---\n\n".join(
        f"[Note {n.id}] **{n.title}**\n{n.content}"
        for n in context_notes
    )

    prompt = (
        "You are a personal knowledge assistant. Answer the user's question using "
        "only the notes provided below. If the notes don't contain enough information, "
        "say so clearly — do not invent facts.\n\n"
        f"## Relevant notes\n\n{context}\n\n"
        f"## Question\n\n{question}\n\n"
        "## Answer (be concise and direct):"
    )

    try:
        from rich.console import Console
        from rich.rule import Rule

        console = Console()
        note_ids = ", ".join(f"#{nid}" for nid, _ in hits)
        console.print(
            Rule(f"[bold cyan]memex[/bold cyan] · [dim]relevant: {note_ids}[/dim]")
        )
    except ImportError:
        print(f"\n--- AI Answer (from notes {', '.join(str(nid) for nid, _ in hits)}) ---")

    client = anthropic.Anthropic(api_key=api_key)
    with client.messages.stream(
        model=model,
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    print("\n")
