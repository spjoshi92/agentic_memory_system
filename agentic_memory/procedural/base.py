"""
Procedural Memory — Abstract base class and Procedure data model.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class Procedure:
    """A saved step-by-step tool-call sequence that solved a particular task type."""

    task_type: str
    steps: List[Dict[str, Any]]          # list of {tool, input, output} dicts
    run_id: Optional[str] = None
    success_count: int = 0
    failure_count: int = 0
    last_used: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    procedure_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 0.0

    def to_context_string(self) -> str:
        """Format this procedure for injection into an agent prompt."""
        lines = [f"[Procedure for '{self.task_type}' — success rate: {self.success_rate:.0%}]"]
        for i, step in enumerate(self.steps, 1):
            tool = step.get("tool", "unknown")
            inp = step.get("input", "")
            lines.append(f"  Step {i}: {tool}({inp})")
        return "\n".join(lines)


class ProceduralBackend(ABC):
    """Abstract interface that all procedural memory backends must implement."""

    @abstractmethod
    def save_procedure(
        self,
        task_type: str,
        steps: List[Dict[str, Any]],
        success: bool = True,
        run_id: Optional[str] = None,
    ) -> Procedure:
        """Persist a procedure (or update an existing one for the same task_type)."""

    @abstractmethod
    def get_best_procedure(self, task_type: str) -> Optional[Procedure]:
        """Return the highest-success-rate procedure for this task type."""

    @abstractmethod
    def get_all_procedures(self) -> List[Procedure]:
        """Return all stored procedures."""

    @abstractmethod
    def update_outcome(self, procedure_id: str, success: bool) -> bool:
        """Record a success or failure for this procedure. Returns True if found."""

    @abstractmethod
    def delete_procedure(self, procedure_id: str) -> bool:
        """Delete a procedure by ID. Returns True if found and deleted."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored procedures."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all procedures."""
