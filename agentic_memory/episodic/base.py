"""
Episodic Memory — Abstract base class and data model.

An "episode" is a single agent run: input, output, tools used, timestamp.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional


@dataclass
class Episode:
    """Represents one agent run stored in episodic memory."""

    input_text: str
    output_text: str
    tools_used: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    episode_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: Optional[List[float]] = field(default=None, repr=False)

    def to_context_string(self) -> str:
        """Format this episode for injection into an agent prompt."""
        ts = self.timestamp.strftime("%Y-%m-%d %H:%M UTC")
        tools = ", ".join(self.tools_used) if self.tools_used else "none"
        return (
            f"[Past Run — {ts}]\n"
            f"  Input   : {self.input_text}\n"
            f"  Output  : {self.output_text}\n"
            f"  Tools   : {tools}\n"
        )


class EpisodicBackend(ABC):
    """Abstract interface that all episodic memory backends must implement."""

    @abstractmethod
    def save_episode(
        self,
        input_text: str,
        output_text: str,
        tools_used: Optional[List[str]] = None,
        timestamp: Optional[datetime] = None,
    ) -> Episode:
        """Persist a new episode and return it."""

    @abstractmethod
    def get_similar_episodes(self, query: str, top_k: int = 3) -> List[Episode]:
        """Return the top-k most semantically similar past episodes."""

    @abstractmethod
    def get_all_episodes(self) -> List[Episode]:
        """Return all stored episodes."""

    @abstractmethod
    def delete_episode(self, episode_id: str) -> bool:
        """Delete a specific episode by ID. Returns True if found and deleted."""

    @abstractmethod
    def delete_old_episodes(self, days: int) -> int:
        """Delete episodes older than `days` days. Returns count of deleted rows."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored episodes."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all episodes."""
