"""
memory-cli — Developer CLI for inspecting and debugging agent memories.

Usage::

    memory-cli list
    memory-cli list --type semantic --limit 20
    memory-cli search "authentication bug"
    memory-cli delete <memory_id> --type episodic
    memory-cli stats

Configuration via environment variables:
    MEMORY_EPISODIC_BACKEND     sqlite (default) | postgresql
    MEMORY_SEMANTIC_BACKEND     chromadb (default) | pgvector
    MEMORY_PROCEDURAL_BACKEND   sqlite (default) | postgresql
    MEMORY_DB_PATH              Path to SQLite file (default: ./memory.db)
    MEMORY_CHROMA_PATH          Path to ChromaDB dir (default: ./chroma_db)
    MEMORY_CONNECTION_STRING    PostgreSQL DSN (required for pg backends)
"""

from __future__ import annotations

import os
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import box

app = typer.Typer(
    name="memory-cli",
    help="Inspect and manage agentic memory stores.",
    no_args_is_help=True,
)
console = Console()


def _get_manager():
    """Build a MemoryManager from environment variables."""
    from agentic_memory import MemoryManager

    episodic_backend = os.environ.get("MEMORY_EPISODIC_BACKEND", "sqlite")
    semantic_backend = os.environ.get("MEMORY_SEMANTIC_BACKEND", "sqlite")
    procedural_backend = os.environ.get("MEMORY_PROCEDURAL_BACKEND", "sqlite")
    db_path = os.environ.get("MEMORY_DB_PATH", "./memory.db")
    chroma_path = os.environ.get("MEMORY_CHROMA_PATH", "./chroma_db")
    connection_string = os.environ.get("MEMORY_CONNECTION_STRING", "")

    kwargs = {"db_path": db_path, "chroma_path": chroma_path}
    if connection_string:
        kwargs["connection_string"] = connection_string

    return MemoryManager(
        episodic_backend=episodic_backend,
        semantic_backend=semantic_backend,
        procedural_backend=procedural_backend,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# memory-cli list
# ---------------------------------------------------------------------------

@app.command("list")
def cmd_list(
    type: str = typer.Option(
        "all",
        "--type", "-t",
        help="Memory type: all | episodic | semantic | procedural",
    ),
    limit: int = typer.Option(20, "--limit", "-n", help="Max rows to display"),
):
    """List stored memories."""
    manager = _get_manager()

    if type in ("all", "episodic"):
        episodes = manager.episodic.get_all_episodes()[:limit]
        _render_episodes_table(episodes)

    if type in ("all", "semantic"):
        facts = manager.semantic.get_all_facts()[:limit]
        _render_facts_table(facts)

    if type in ("all", "procedural"):
        procedures = manager.procedural.get_all_procedures()[:limit]
        _render_procedures_table(procedures)


# ---------------------------------------------------------------------------
# memory-cli search
# ---------------------------------------------------------------------------

@app.command("search")
def cmd_search(
    query: str = typer.Argument(..., help="Search query"),
    type: str = typer.Option(
        "all",
        "--type", "-t",
        help="Memory type: all | episodic | semantic | procedural",
    ),
    limit: int = typer.Option(5, "--limit", "-n", help="Max results to display"),
):
    """Search memories by semantic similarity."""
    manager = _get_manager()

    console.print(f"\n[bold cyan]Searching for:[/bold cyan] {query!r}\n")

    if type in ("all", "episodic"):
        episodes = manager.episodic.get_similar_episodes(query, top_k=limit)
        _render_episodes_table(episodes, title="Matching Episodes")

    if type in ("all", "semantic"):
        facts = manager.semantic.search_facts(query, top_k=limit)
        _render_facts_table(facts, title="Matching Facts")

    if type in ("all", "procedural"):
        from agentic_memory.manager import _infer_task_type
        task_type = _infer_task_type(query)
        proc = manager.procedural.get_best_procedure(task_type)
        procs = [proc] if proc else []
        _render_procedures_table(procs, title=f"Best Procedure (task_type={task_type!r})")


# ---------------------------------------------------------------------------
# memory-cli delete
# ---------------------------------------------------------------------------

@app.command("delete")
def cmd_delete(
    memory_id: str = typer.Argument(..., help="UUID of the memory to delete"),
    type: str = typer.Option(
        ...,
        "--type", "-t",
        help="Memory type: episodic | semantic | procedural",
    ),
):
    """Delete a specific memory by ID."""
    manager = _get_manager()
    deleted = manager.forget(memory_id, memory_type=type)
    if deleted:
        console.print(f"[green]✓ Deleted[/green] {type} memory [bold]{memory_id}[/bold]")
    else:
        console.print(f"[red]✗ Not found[/red]: {type} memory [bold]{memory_id}[/bold]")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# memory-cli stats
# ---------------------------------------------------------------------------

@app.command("stats")
def cmd_stats():
    """Show memory store statistics."""
    manager = _get_manager()
    s = manager.stats()
    console.print(
        f"\n[bold green]{s['episodic']}[/bold green] episodic  |  "
        f"[bold blue]{s['semantic']}[/bold blue] semantic  |  "
        f"[bold magenta]{s['procedural']}[/bold magenta] procedural\n"
    )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _render_episodes_table(episodes, title: str = "Episodic Memory") -> None:
    if not episodes:
        console.print(f"[dim]{title}: (empty)[/dim]\n")
        return
    table = Table(title=title, box=box.ROUNDED, show_lines=True)
    table.add_column("ID", style="dim", width=12)
    table.add_column("Timestamp", width=20)
    table.add_column("Input", width=35)
    table.add_column("Output", width=35)
    table.add_column("Tools")
    for ep in episodes:
        table.add_row(
            ep.episode_id[:8] + "...",
            ep.timestamp.strftime("%Y-%m-%d %H:%M"),
            ep.input_text[:80],
            ep.output_text[:80],
            ", ".join(ep.tools_used) or "—",
        )
    console.print(table)
    console.print()


def _render_facts_table(facts, title: str = "Semantic Memory") -> None:
    if not facts:
        console.print(f"[dim]{title}: (empty)[/dim]\n")
        return
    table = Table(title=title, box=box.ROUNDED, show_lines=True)
    table.add_column("ID", style="dim", width=12)
    table.add_column("Timestamp", width=20)
    table.add_column("Fact", width=70)
    table.add_column("Source Run", width=12)
    for f in facts:
        table.add_row(
            f.fact_id[:8] + "...",
            f.timestamp.strftime("%Y-%m-%d %H:%M"),
            f.fact_text[:200],
            (f.source_run_id or "")[:8] or "manual",
        )
    console.print(table)
    console.print()


def _render_procedures_table(procedures, title: str = "Procedural Memory") -> None:
    if not procedures:
        console.print(f"[dim]{title}: (empty)[/dim]\n")
        return
    table = Table(title=title, box=box.ROUNDED, show_lines=True)
    table.add_column("ID", style="dim", width=12)
    table.add_column("Task Type", width=20)
    table.add_column("Steps", width=8)
    table.add_column("Success %", width=10)
    table.add_column("Last Used", width=20)
    for p in procedures:
        table.add_row(
            p.procedure_id[:8] + "...",
            p.task_type,
            str(len(p.steps)),
            f"{p.success_rate:.0%}",
            p.last_used.strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)
    console.print()


if __name__ == "__main__":
    app()
