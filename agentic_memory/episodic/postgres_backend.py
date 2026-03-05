"""
Episodic Memory — PostgreSQL Backend.

Uses SQLAlchemy Core for portability and pgvector for native similarity search
(falls back to Python-side ranking if pgvector is not installed).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from agentic_memory.episodic.base import Episode, EpisodicBackend
from agentic_memory.embeddings import get_embedding, rank_by_similarity

try:
    from sqlalchemy import (
        create_engine, text, Column, String, Text, DateTime, MetaData, Table
    )
    from sqlalchemy.dialects.postgresql import insert as pg_insert
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False

try:
    from pgvector.sqlalchemy import Vector
    _PGVECTOR_AVAILABLE = True
except ImportError:
    _PGVECTOR_AVAILABLE = False

_EMBEDDING_DIM = 384  # all-MiniLM-L6-v2


class PostgreSQLEpisodicBackend(EpisodicBackend):
    """
    PostgreSQL-backed episodic memory store.

    Args:
        connection_string: SQLAlchemy connection string, e.g.
            "postgresql://user:pass@localhost:5432/mydb"
    """

    def __init__(self, connection_string: str) -> None:
        if not _SA_AVAILABLE:
            raise ImportError(
                "SQLAlchemy is required for the PostgreSQL backend. "
                "Install it with: pip install sqlalchemy psycopg2-binary"
            )
        self._engine = create_engine(connection_string, pool_pre_ping=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._engine.connect() as conn:
            if _PGVECTOR_AVAILABLE:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS episodes (
                        episode_id  TEXT PRIMARY KEY,
                        input_text  TEXT NOT NULL,
                        output_text TEXT NOT NULL,
                        tools_used  TEXT NOT NULL DEFAULT '[]',
                        embedding   vector(384),
                        timestamp   TIMESTAMPTZ NOT NULL
                    )
                """))
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS episodes_embedding_idx
                    ON episodes USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                """))
            else:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS episodes (
                        episode_id  TEXT PRIMARY KEY,
                        input_text  TEXT NOT NULL,
                        output_text TEXT NOT NULL,
                        tools_used  TEXT NOT NULL DEFAULT '[]',
                        embedding   TEXT NOT NULL DEFAULT '[]',
                        timestamp   TIMESTAMPTZ NOT NULL
                    )
                """))
            conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save_episode(
        self,
        input_text: str,
        output_text: str,
        tools_used: Optional[List[str]] = None,
        timestamp: Optional[datetime] = None,
    ) -> Episode:
        embedding = get_embedding(f"{input_text} {output_text}")
        ts = timestamp or datetime.now(timezone.utc)
        episode = Episode(
            input_text=input_text,
            output_text=output_text,
            tools_used=tools_used or [],
            timestamp=ts,
            embedding=embedding,
        )
        emb_val = embedding if _PGVECTOR_AVAILABLE else json.dumps(embedding)
        with self._engine.connect() as conn:
            conn.execute(
                text("""
                    INSERT INTO episodes
                        (episode_id, input_text, output_text, tools_used, embedding, timestamp)
                    VALUES
                        (:eid, :inp, :out, :tools, :emb, :ts)
                """),
                dict(
                    eid=episode.episode_id,
                    inp=episode.input_text,
                    out=episode.output_text,
                    tools=json.dumps(episode.tools_used),
                    emb=emb_val,
                    ts=ts,
                ),
            )
            conn.commit()
        return episode

    def delete_episode(self, episode_id: str) -> bool:
        with self._engine.connect() as conn:
            result = conn.execute(
                text("DELETE FROM episodes WHERE episode_id = :eid"),
                {"eid": episode_id},
            )
            conn.commit()
            return result.rowcount > 0

    def delete_old_episodes(self, days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        with self._engine.connect() as conn:
            result = conn.execute(
                text("DELETE FROM episodes WHERE timestamp < :cutoff"),
                {"cutoff": cutoff},
            )
            conn.commit()
            return result.rowcount

    def clear(self) -> None:
        with self._engine.connect() as conn:
            conn.execute(text("DELETE FROM episodes"))
            conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_all_episodes(self) -> List[Episode]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT * FROM episodes ORDER BY timestamp DESC")
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def get_similar_episodes(self, query: str, top_k: int = 3) -> List[Episode]:
        query_emb = get_embedding(query)

        if _PGVECTOR_AVAILABLE:
            # Use pgvector's native cosine distance operator
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text("""
                        SELECT *, 1 - (embedding <=> :emb::vector) AS similarity
                        FROM episodes
                        ORDER BY embedding <=> :emb::vector
                        LIMIT :k
                    """),
                    {"emb": query_emb, "k": top_k},
                ).fetchall()
            return [self._row_to_episode(r) for r in rows]

        # Fallback: Python-side cosine similarity
        all_episodes = self.get_all_episodes()
        return rank_by_similarity(
            query_embedding=query_emb,
            candidates=all_episodes,
            embedding_fn=lambda ep: ep.embedding or [],
            top_k=top_k,
        )

    def count(self) -> int:
        with self._engine.connect() as conn:
            return conn.execute(text("SELECT COUNT(*) FROM episodes")).scalar()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_episode(self, row) -> Episode:
        embedding = row.embedding
        if isinstance(embedding, str):
            embedding = json.loads(embedding)
        elif hasattr(embedding, "tolist"):
            embedding = embedding.tolist()
        return Episode(
            episode_id=row.episode_id,
            input_text=row.input_text,
            output_text=row.output_text,
            tools_used=json.loads(row.tools_used),
            embedding=embedding,
            timestamp=row.timestamp
            if isinstance(row.timestamp, datetime)
            else datetime.fromisoformat(str(row.timestamp)),
        )
