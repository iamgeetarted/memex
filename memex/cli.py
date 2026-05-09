"""Command-line interface for memex — personal knowledge base."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .models import Note
from .storage import add_note, delete_note, get_note, load_notes, update_note


# ── Formatting helpers ────────────────────────────────────────────────────────

def _make_table(notes: list[Note], title: str | None = None) -> None:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    if not notes:
        msg = "[dim]No notes found.[/dim]"
        if title:
            console.print(Panel(msg, title=title, border_style="dim", box=box.ROUNDED))
        else:
            console.print(msg)
        return

    t = Table(
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        border_style="cyan",
        expand=False,
    )
    t.add_column("ID", style="dim", justify="right", width=4, no_wrap=True)
    t.add_column("Title", style="bold white")
    t.add_column("Tags", style="yellow", no_wrap=True)
    t.add_column("Updated", style="dim", no_wrap=True)

    for n in notes:
        tags = ", ".join(n.tags) if n.tags else ""
        t.add_row(str(n.id), n.title, tags, n.updated[:10])

    panel_title = title or f"memex  [{len(notes)} note{'s' if len(notes) != 1 else ''}]"
    console.print(Panel(t, title=panel_title, border_style="cyan", box=box.ROUNDED))


def _show_note(note: Note) -> None:
    from rich import box
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.text import Text

    console = Console()
    tags_str = ("  [yellow]" + "  ".join(f"#{t}" for t in note.tags) + "[/yellow]") if note.tags else ""
    header = f"[bold white]{note.title}[/bold white]{tags_str}  [dim]#{note.id}[/dim]"
    body = Markdown(note.content)
    console.print(Panel(body, title=header, subtitle=f"[dim]{note.updated}[/dim]",
                        border_style="cyan", box=box.ROUNDED))


# ── Command handlers ──────────────────────────────────────────────────────────

def cmd_add(args: argparse.Namespace) -> None:
    """Add a new note, reading content from --content flag or stdin."""
    from rich.console import Console

    console = Console()

    if args.content:
        content = args.content
    elif not sys.stdin.isatty():
        content = sys.stdin.read().strip()
    else:
        console.print("[dim]Enter note content (Ctrl-D to finish):[/dim]")
        try:
            lines = []
            while True:
                lines.append(input())
        except EOFError:
            pass
        content = "\n".join(lines).strip()

    if not content:
        console.print("[red]✗ Content cannot be empty.[/red]")
        sys.exit(1)

    tags = [t.strip() for t in args.tags.split(",")] if args.tags else []
    note = add_note(args.title, content, tags=tags)
    tag_str = f"  [yellow]{' '.join('#' + t for t in note.tags)}[/yellow]" if note.tags else ""
    console.print(
        f"[green]✓[/green] Note [dim]#{note.id}[/dim] added: "
        f"[bold]{note.title}[/bold]{tag_str}"
    )


def cmd_list(args: argparse.Namespace) -> None:
    """List all notes, optionally filtered by tag."""
    notes = load_notes()
    if args.tag:
        notes = [n for n in notes if args.tag in n.tags]
    if args.format == "json":
        print(json.dumps([n.to_dict() for n in notes], indent=2))
    else:
        title = f"memex  [tag={args.tag}]" if args.tag else None
        _make_table(notes, title=title)


def cmd_show(args: argparse.Namespace) -> None:
    """Show the full content of a note."""
    note = get_note(args.id)
    if note is None:
        _console_err(f"Note #{args.id} not found.")
        sys.exit(1)
    _show_note(note)


def cmd_delete(args: argparse.Namespace) -> None:
    from rich.console import Console

    console = Console()
    if delete_note(args.id):
        console.print(f"[green]✓ Deleted note #{args.id}[/green]")
    else:
        console.print(f"[red]✗ Note #{args.id} not found[/red]")
        sys.exit(1)


def cmd_edit(args: argparse.Namespace) -> None:
    from rich.console import Console

    console = Console()
    tags = [t.strip() for t in args.tags.split(",")] if args.tags else None
    if not args.title and args.content is None and tags is None:
        console.print("[yellow]Nothing to change — provide --title, --content, or --tags[/yellow]")
        return
    if update_note(args.id, title=args.title, content=args.content, tags=tags):
        console.print(f"[green]✓ Updated note #{args.id}[/green]")
    else:
        console.print(f"[red]✗ Note #{args.id} not found[/red]")
        sys.exit(1)


def cmd_search(args: argparse.Namespace) -> None:
    """Semantic search over all notes using TF-IDF cosine similarity."""
    from rich.console import Console
    from rich.rule import Rule

    from .vectors import VectorIndex

    console = Console()
    notes = load_notes()
    if not notes:
        console.print("[dim]No notes yet. Add one with: memex add[/dim]")
        return

    index = VectorIndex()
    index.build(notes)
    hits = index.search(args.query, top_k=args.top_k)

    if not hits:
        console.print(f'[dim]No results for "{args.query}"[/dim]')
        return

    note_map = {n.id: n for n in notes}
    result_notes = [note_map[nid] for nid, _ in hits if nid in note_map]
    scores = {nid: score for nid, score in hits}

    console.print(Rule(f'[bold cyan]Search: "{args.query}"[/bold cyan]'))
    for n in result_notes:
        score_pct = int(scores[n.id] * 100)
        _show_note(n)
        console.print(f"  [dim]relevance: {score_pct}%[/dim]\n")


def cmd_ask(args: argparse.Namespace) -> None:
    """Ask a question and get an AI answer grounded in your notes."""
    from .qa import ask

    ask(args.question, top_k=args.top_k)


def cmd_export(args: argparse.Namespace) -> None:
    """Export all notes as JSON or Markdown."""
    from datetime import datetime, timezone
    from pathlib import Path

    notes = load_notes()
    fmt = args.format

    if fmt == "json":
        output = json.dumps([n.to_dict() for n in notes], indent=2)
    else:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines: list[str] = [
            "# memex export",
            f"",
            f"_Generated {now} — {len(notes)} note(s)_",
            "",
        ]
        for n in notes:
            tags_str = "  " + " ".join(f"`#{t}`" for t in n.tags) if n.tags else ""
            lines += [
                f"## {n.title}{tags_str}",
                f"",
                f"_#{n.id} · created {n.created[:10]} · updated {n.updated[:10]}_",
                "",
                n.content,
                "",
            ]
        output = "\n".join(lines)

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        from rich.console import Console
        Console().print(f"[green]✓ Exported {len(notes)} note(s) ({fmt}) → {args.output}[/green]")
    else:
        print(output)


def _console_err(msg: str) -> None:
    try:
        from rich.console import Console
        Console(stderr=True).print(f"[red]✗ {msg}[/red]")
    except ImportError:
        print(f"Error: {msg}", file=sys.stderr)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="memex",
        description="Personal knowledge base — semantic search and AI Q&A in your terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  memex add "Python async" --content "asyncio + httpx pattern..." --tags python,async
  memex add "SSH tips" < notes/ssh.md
  memex list
  memex list --tag python
  memex search "asyncio event loop"
  memex ask "how do I retry async HTTP requests?"
  memex show 3
  memex edit 3 --title "Python async patterns"
  memex delete 5
  memex export --format markdown > knowledge.md
""",
    )
    parser.add_argument("--version", action="version", version=f"memex {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # add
    p_add = sub.add_parser("add", help="Add a new note")
    p_add.add_argument("title", help="Note title")
    p_add.add_argument("--content", "-c", help="Note body (omit to read from stdin)")
    p_add.add_argument(
        "--tags", "-t", metavar="TAG1,TAG2",
        help="Comma-separated tags",
    )
    p_add.set_defaults(func=cmd_add)

    # list
    p_list = sub.add_parser("list", help="List all notes")
    p_list.add_argument("--tag", "-t", help="Filter by tag")
    p_list.add_argument(
        "--format", "-f", choices=["table", "json"], default="table",
        help="Output format (default: table)",
    )
    p_list.set_defaults(func=cmd_list)

    # show
    p_show = sub.add_parser("show", help="Show the full content of a note")
    p_show.add_argument("id", type=int, help="Note ID")
    p_show.set_defaults(func=cmd_show)

    # delete
    p_del = sub.add_parser("delete", help="Delete a note by ID")
    p_del.add_argument("id", type=int, help="Note ID")
    p_del.set_defaults(func=cmd_delete)

    # edit
    p_edit = sub.add_parser("edit", help="Edit a note's title, content, or tags")
    p_edit.add_argument("id", type=int, help="Note ID")
    p_edit.add_argument("--title", help="New title")
    p_edit.add_argument("--content", help="New content")
    p_edit.add_argument("--tags", metavar="TAG1,TAG2", help="Replace tags (comma-separated)")
    p_edit.set_defaults(func=cmd_edit)

    # search
    p_search = sub.add_parser("search", help="Semantic search using TF-IDF cosine similarity")
    p_search.add_argument("query", help="Natural-language query")
    p_search.add_argument(
        "--top", "-k", type=int, default=5, dest="top_k", metavar="N",
        help="Max results to return (default: 5)",
    )
    p_search.set_defaults(func=cmd_search)

    # ask
    p_ask = sub.add_parser(
        "ask",
        help="Ask Claude a question grounded in your notes (requires ANTHROPIC_API_KEY)",
    )
    p_ask.add_argument("question", help="Your question")
    p_ask.add_argument(
        "--top", "-k", type=int, default=5, dest="top_k", metavar="N",
        help="Number of relevant notes to retrieve (default: 5)",
    )
    p_ask.set_defaults(func=cmd_ask)

    # export
    p_export = sub.add_parser("export", help="Export all notes as JSON or Markdown")
    p_export.add_argument(
        "--format", "-f", choices=["json", "markdown"], default="markdown",
        help="Output format (default: markdown)",
    )
    p_export.add_argument("--output", "-o", metavar="FILE", help="Write to FILE instead of stdout")
    p_export.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


def entry_point() -> None:
    main()
