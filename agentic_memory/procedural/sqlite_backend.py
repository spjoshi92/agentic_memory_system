"""
Procedural Memory — SQLite Backend.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentic_memory.procedural.base import Procedure, ProceduralBackend

_DDL = """
CREATE TABLE IF NOT EXISTS procedures (
    procedure_id  TEXT PRIMARY KEY,
    task_type     TEXT NOT NULL,
    steps_json    TEXT NOT NULL,
    success_count INTEGER NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    last_used     TEXT NOT NULL,
    run_id        TEXT
);
CREATE INDEX IF NOT EXISTS idx_procedures_task_type ON procedures (task_type);
"""


class SQLiteProceduralBackend(ProceduralBackend):
    """
    SQLite-backed procedural memory store.

    One procedure record is stored per (task_type, run_id) pair.
    Success/failure counts accumulate across calls to update_outcome().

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
            conn.executescript(_DDL)
            conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save_procedure(
        self,
        task_type: str,
        steps: List[Dict[str, Any]],
        success: bool = True,
        run_id: Optional[str] = None,
    ) -> Procedure:
        proc = Procedure(
            task_type=task_type,
            steps=steps,
            run_id=run_id,
            success_count=1 if success else 0,
            failure_count=0 if success else 1,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO procedures
                    (procedure_id, task_type, steps_json, success_count, failure_count, last_used, run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    proc.procedure_id,
                    proc.task_type,
                    json.dumps(proc.steps),
                    proc.success_count,
                    proc.failure_count,
                    proc.last_used.isoformat(),
                    proc.run_id,
                ),
            )
            conn.commit()
        return proc

    def update_outcome(self, procedure_id: str, success: bool) -> bool:
        col = "success_count" if success else "failure_count"
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE procedures SET {col} = {col} + 1, last_used = ? WHERE procedure_id = ?",
                (datetime.now(timezone.utc).isoformat(), procedure_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def delete_procedure(self, procedure_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM procedures WHERE procedure_id = ?", (procedure_id,)
            )
            conn.commit()
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM procedures")
            conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_best_procedure(self, task_type: str) -> Optional[Procedure]:
        with self._connect() as conn:
            # Rank by success_rate descending (success / (success + failure))
            row = conn.execute(
                """
                SELECT *,
                    CAST(success_count AS REAL) /
                    NULLIF(success_count + failure_count, 0) AS sr
                FROM procedures
                WHERE task_type = ?
                ORDER BY sr DESC, last_used DESC
                LIMIT 1
                """,
                (task_type,),
            ).fetchone()
        return self._row_to_procedure(row) if row else None

    def get_all_procedures(self) -> List[Procedure]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM procedures ORDER BY last_used DESC"
            ).fetchall()
        return [self._row_to_procedure(r) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM procedures").fetchone()[0]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_procedure(self, row: sqlite3.Row) -> Procedure:
        return Procedure(
            procedure_id=row["procedure_id"],
            task_type=row["task_type"],
            steps=json.loads(row["steps_json"]),
            success_count=row["success_count"],
            failure_count=row["failure_count"],
            last_used=datetime.fromisoformat(row["last_used"]),
            run_id=row["run_id"],
        )
