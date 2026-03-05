"""
Semantic Memory — Abstract base class and Fact data model.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional


@dataclass
class Fact:
    """A single piece of knowledge stored in semantic memory."""

    fact_text: str
    source_run_id: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    fact_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: Optional[List[float]] = field(default=None, repr=False)

    def to_context_string(self) -> str:
        """Format this fact for injection into an agent prompt."""
        return f"- {self.fact_text}"


class SemanticBackend(ABC):
    """Abstract interface that all semantic memory backends must implement."""

    @abstractmethod
    def save_fact(
        self,
        fact_text: str,
        source_run_id: Optional[str] = None,
    ) -> Fact:
        """Persist a new fact."""

    @abstractmethod
    def search_facts(self, query: str, top_k: int = 5) -> List[Fact]:
        """Return facts most semantically relevant to the query."""

    @abstractmethod
    def get_all_facts(self) -> List[Fact]:
        """Return all stored facts."""

    @abstractmethod
    def delete_fact(self, fact_id: str) -> bool:
        """Delete a fact by ID. Returns True if found and deleted."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored facts."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all facts."""
