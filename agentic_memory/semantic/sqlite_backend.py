"""
Semantic Memory — SQLite Backend.

Stores facts as embeddings in a local SQLite database collection.
Similarity search is handled via Python in-memory.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from agentic_memory.semantic.base import Fact, SemanticBackend
from agentic_memory.embeddings import get_embedding, rank_by_similarity

_DDL = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id       TEXT PRIMARY KEY,
    fact_text     TEXT NOT NULL,
    source_run_id TEXT,
    embedding     TEXT NOT NULL,
    timestamp     TEXT NOT NULL
);
"""


class SQLiteSemanticBackend(SemanticBackend):
    """
    SQLite-backed semantic memory store.

    Args:
        db_path: Path to the SQLite database file (default: ./memory.db).
    """

    def __init__(self, db_path: str = "./memory.db") -> None:
        self._db_path = str(Path(db_path).expanduser().resolve())
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_DDL)
            conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save_fact(
        self,
        fact_text: str,
        source_run_id: Optional[str] = None,
    ) -> Fact:
        embedding = get_embedding(fact_text)
        fact = Fact(
            fact_text=fact_text,
            source_run_id=source_run_id,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts
                    (fact_id, fact_text, source_run_id, embedding, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    fact.fact_id,
                    fact.fact_text,
                    fact.source_run_id,
                    json.dumps(embedding),
                    fact.timestamp.isoformat(),
                ),
            )
            conn.commit()
        return fact

    def delete_fact(self, fact_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE fact_id = ?", (fact_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM facts")
            conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search_facts(self, query: str, top_k: int = 5) -> List[Fact]:
        all_facts = self.get_all_facts()
        if not all_facts:
            return []
        query_emb = get_embedding(query)
        return rank_by_similarity(
            query_embedding=query_emb,
            candidates=all_facts,
            embedding_fn=lambda f: f.embedding or [],
            top_k=top_k,
        )

    def get_all_facts(self) -> List[Fact]:
        with self._connect() as conn:
             rows = conn.execute("SELECT * FROM facts ORDER BY timestamp DESC").fetchall()
        return [self._row_to_fact(r) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_fact(self, row: sqlite3.Row) -> Fact:
        return Fact(
            fact_id=row["fact_id"],
            fact_text=row["fact_text"],
            source_run_id=row["source_run_id"],
            embedding=json.loads(row["embedding"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )
