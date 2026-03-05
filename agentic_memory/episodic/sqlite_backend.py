"""
Episodic Memory — SQLite Backend.

Stores episodes in a local SQLite database file.
Similarity ranking is done in Python using cosine similarity
(no vector extension required).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Optional

from agentic_memory.episodic.base import Episode, EpisodicBackend
from agentic_memory.embeddings import get_embedding, rank_by_similarity

_DDL = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id   TEXT PRIMARY KEY,
    input_text   TEXT NOT NULL,
    output_text  TEXT NOT NULL,
    tools_used   TEXT NOT NULL DEFAULT '[]',
    embedding    TEXT NOT NULL,
    timestamp    TEXT NOT NULL
);
"""


class SQLiteEpisodicBackend(EpisodicBackend):
    """
    SQLite-backed episodic memory store.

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
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes
                    (episode_id, input_text, output_text, tools_used, embedding, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    episode.episode_id,
                    episode.input_text,
                    episode.output_text,
                    json.dumps(episode.tools_used),
                    json.dumps(episode.embedding),
                    episode.timestamp.isoformat(),
                ),
            )
            conn.commit()
        return episode

    def delete_episode(self, episode_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM episodes WHERE episode_id = ?", (episode_id,)
            )
            conn.commit()
            return cur.rowcount > 0

    def delete_old_episodes(self, days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM episodes WHERE timestamp < ?", (cutoff,)
            )
            conn.commit()
            return cur.rowcount

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM episodes")
            conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_all_episodes(self) -> List[Episode]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes ORDER BY timestamp DESC"
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def get_similar_episodes(self, query: str, top_k: int = 3) -> List[Episode]:
        all_episodes = self.get_all_episodes()
        if not all_episodes:
            return []
        query_emb = get_embedding(query)
        return rank_by_similarity(
            query_embedding=query_emb,
            candidates=all_episodes,
            embedding_fn=lambda ep: ep.embedding or [],
            top_k=top_k,
        )

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        return Episode(
            episode_id=row["episode_id"],
            input_text=row["input_text"],
            output_text=row["output_text"],
            tools_used=json.loads(row["tools_used"]),
            embedding=json.loads(row["embedding"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )
