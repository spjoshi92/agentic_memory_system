"""
Procedural Memory — PostgreSQL Backend.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agentic_memory.procedural.base import Procedure, ProceduralBackend

try:
    from sqlalchemy import create_engine, text
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False


class PostgreSQLProceduralBackend(ProceduralBackend):
    """
    PostgreSQL-backed procedural memory store.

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
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS procedures (
                    procedure_id  TEXT PRIMARY KEY,
                    task_type     TEXT NOT NULL,
                    steps_json    TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    last_used     TIMESTAMPTZ NOT NULL,
                    run_id        TEXT
                )
            """))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_procedures_task_type ON procedures (task_type)"
            ))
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
        with self._engine.connect() as conn:
            conn.execute(
                text("""
                    INSERT INTO procedures
                        (procedure_id, task_type, steps_json, success_count, failure_count, last_used, run_id)
                    VALUES (:pid, :tt, :sj, :sc, :fc, :lu, :rid)
                """),
                dict(
                    pid=proc.procedure_id, tt=proc.task_type,
                    sj=json.dumps(proc.steps), sc=proc.success_count,
                    fc=proc.failure_count, lu=proc.last_used, rid=proc.run_id,
                ),
            )
            conn.commit()
        return proc

    def update_outcome(self, procedure_id: str, success: bool) -> bool:
        col = "success_count" if success else "failure_count"
        with self._engine.connect() as conn:
            result = conn.execute(
                text(
                    f"UPDATE procedures SET {col} = {col} + 1, last_used = :ts "
                    "WHERE procedure_id = :pid"
                ),
                {"ts": datetime.now(timezone.utc), "pid": procedure_id},
            )
            conn.commit()
            return result.rowcount > 0

    def delete_procedure(self, procedure_id: str) -> bool:
        with self._engine.connect() as conn:
            result = conn.execute(
                text("DELETE FROM procedures WHERE procedure_id = :pid"), {"pid": procedure_id}
            )
            conn.commit()
            return result.rowcount > 0

    def clear(self) -> None:
        with self._engine.connect() as conn:
            conn.execute(text("DELETE FROM procedures"))
            conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_best_procedure(self, task_type: str) -> Optional[Procedure]:
        with self._engine.connect() as conn:
            row = conn.execute(
                text("""
                    SELECT *,
                        CAST(success_count AS FLOAT) /
                        NULLIF(success_count + failure_count, 0) AS sr
                    FROM procedures
                    WHERE task_type = :tt
                    ORDER BY sr DESC NULLS LAST, last_used DESC
                    LIMIT 1
                """),
                {"tt": task_type},
            ).fetchone()
        return self._row_to_procedure(row) if row else None

    def get_all_procedures(self) -> List[Procedure]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT * FROM procedures ORDER BY last_used DESC")
            ).fetchall()
        return [self._row_to_procedure(r) for r in rows]

    def count(self) -> int:
        with self._engine.connect() as conn:
            return conn.execute(text("SELECT COUNT(*) FROM procedures")).scalar()

    def _row_to_procedure(self, row) -> Procedure:
        return Procedure(
            procedure_id=row.procedure_id,
            task_type=row.task_type,
            steps=json.loads(row.steps_json),
            success_count=row.success_count,
            failure_count=row.failure_count,
            last_used=row.last_used if isinstance(row.last_used, datetime)
                else datetime.fromisoformat(str(row.last_used)),
            run_id=row.run_id,
        )
