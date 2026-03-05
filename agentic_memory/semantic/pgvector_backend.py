"""
Semantic Memory — pgvector (PostgreSQL) Backend.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from agentic_memory.semantic.base import Fact, SemanticBackend
from agentic_memory.embeddings import get_embedding, rank_by_similarity

try:
    from sqlalchemy import create_engine, text
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False

try:
    from pgvector.sqlalchemy import Vector
    _PGVECTOR_AVAILABLE = True
except ImportError:
    _PGVECTOR_AVAILABLE = False


class PgvectorSemanticBackend(SemanticBackend):
    """
    PostgreSQL + pgvector semantic memory backend.

    Args:
        connection_string: SQLAlchemy connection string.
    """

    def __init__(self, connection_string: str) -> None:
        if not _SA_AVAILABLE:
            raise ImportError(
                "SQLAlchemy is required. Install: pip install sqlalchemy psycopg2-binary"
            )
        self._engine = create_engine(connection_string, pool_pre_ping=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._engine.connect() as conn:
            if _PGVECTOR_AVAILABLE:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS facts (
                        fact_id       TEXT PRIMARY KEY,
                        fact_text     TEXT NOT NULL,
                        source_run_id TEXT,
                        embedding     vector(384),
                        timestamp     TIMESTAMPTZ NOT NULL
                    )
                """))
            else:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS facts (
                        fact_id       TEXT PRIMARY KEY,
                        fact_text     TEXT NOT NULL,
                        source_run_id TEXT,
                        embedding     TEXT NOT NULL DEFAULT '[]',
                        timestamp     TIMESTAMPTZ NOT NULL
                    )
                """))
            conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save_fact(self, fact_text: str, source_run_id: Optional[str] = None) -> Fact:
        embedding = get_embedding(fact_text)
        fact = Fact(fact_text=fact_text, source_run_id=source_run_id)
        emb_val = embedding if _PGVECTOR_AVAILABLE else json.dumps(embedding)
        with self._engine.connect() as conn:
            conn.execute(
                text("""
                    INSERT INTO facts (fact_id, fact_text, source_run_id, embedding, timestamp)
                    VALUES (:fid, :txt, :src, :emb, :ts)
                """),
                dict(fid=fact.fact_id, txt=fact_text, src=source_run_id, emb=emb_val, ts=fact.timestamp),
            )
            conn.commit()
        return fact

    def delete_fact(self, fact_id: str) -> bool:
        with self._engine.connect() as conn:
            result = conn.execute(
                text("DELETE FROM facts WHERE fact_id = :fid"), {"fid": fact_id}
            )
            conn.commit()
            return result.rowcount > 0

    def clear(self) -> None:
        with self._engine.connect() as conn:
            conn.execute(text("DELETE FROM facts"))
            conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search_facts(self, query: str, top_k: int = 5) -> List[Fact]:
        query_emb = get_embedding(query)
        if _PGVECTOR_AVAILABLE:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text("""
                        SELECT * FROM facts
                        ORDER BY embedding <=> :emb::vector
                        LIMIT :k
                    """),
                    {"emb": query_emb, "k": top_k},
                ).fetchall()
            return [self._row_to_fact(r) for r in rows]

        # Fallback
        all_facts = self.get_all_facts()
        return rank_by_similarity(
            query_embedding=query_emb,
            candidates=all_facts,
            embedding_fn=lambda f: f.embedding or [],
            top_k=top_k,
        )

    def get_all_facts(self) -> List[Fact]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT * FROM facts ORDER BY timestamp DESC")
            ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def count(self) -> int:
        with self._engine.connect() as conn:
            return conn.execute(text("SELECT COUNT(*) FROM facts")).scalar()

    def _row_to_fact(self, row) -> Fact:
        emb = row.embedding
        if isinstance(emb, str):
            emb = json.loads(emb)
        elif hasattr(emb, "tolist"):
            emb = emb.tolist()
        return Fact(
            fact_id=row.fact_id,
            fact_text=row.fact_text,
            source_run_id=row.source_run_id,
            embedding=emb,
            timestamp=row.timestamp if isinstance(row.timestamp, datetime)
                else datetime.fromisoformat(str(row.timestamp)),
        )
