# Agentic Memory System

> Persistent episodic, semantic, and procedural memory for LangGraph agents — in one library.

## Why?

LangGraph agents forget everything after each run. This library fixes that by giving your agent three types of persistent memory that work automatically.

## Installation

```bash
pip install agentic-memory

# With ChromaDB support (local vector storage)
pip install "agentic-memory[chromadb]"

# With PostgreSQL / pgvector support
pip install "agentic-memory[postgres]"
```

## Quick Start

```python
from agentic_memory import MemoryManager

# Pure SQLite default — works everywhere!
memory = MemoryManager()

# Wrap your existing LangGraph agent — no other code changes needed
my_agent = memory.wrap(my_agent)

# Run normally — memory works automatically
result = my_agent.invoke({"input": "Summarize the sales report"})
```

## Memory Types

| Type | What it remembers | Example |
|------|-------------------|---------|
| **Episodic** | Past runs (input → output) | "I did this task 2 days ago, here's what I did" |
| **Semantic** | Facts & knowledge | "User prefers Python scripts" |
| **Procedural** | Step-by-step tool sequences | "Fixed this error type in 4 steps before" |

## Manual API

```python
# Inject a fact manually
memory.learn("User prefers concise responses")

# Fetch context before a run
context = memory.before_run("Debug the API error")

# Save memories after a run
memory.after_run(input, output, steps_taken)

# Search across all memory types
results = memory.search("authentication bug")

# Delete a specific memory
memory.forget("abc-123", memory_type="episodic")

# Wipe everything
memory.clear_all()
```

## CLI

```bash
# List memories
memory-cli list
memory-cli list --type semantic --limit 20

# Search
memory-cli search "authentication bug"

# Delete
memory-cli delete <memory_id> --type episodic

# Stats
memory-cli stats
# 42 episodic | 128 semantic | 15 procedural
```

## Backends

| Memory | Backends |
|--------|---------|
| Episodic | `sqlite` (default), `postgresql` |
| Semantic | `sqlite` (default), `chromadb`, `pgvector` |
| Procedural | `sqlite` (default), `postgresql` |

## Configuration

```python
# SQLite (default, no setup needed)
memory = MemoryManager(
    db_path="./memory.db",
)

# Using ChromaDB (requires [chromadb] extra)
memory = MemoryManager(
    semantic_backend="chromadb",
    chroma_path="./chroma_db",
)

# PostgreSQL + pgvector (requires [postgres] extra)
memory = MemoryManager(
    episodic_backend="postgresql",
    semantic_backend="pgvector",
    procedural_backend="postgresql",
    connection_string="postgresql://user:pass@localhost:5432/mydb",
)
```

## License

MIT
