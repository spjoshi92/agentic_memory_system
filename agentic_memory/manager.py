"""
MemoryManager — Core orchestrator for all three memory types.

Coordinates EpisodicBackend, SemanticBackend, and ProceduralBackend.
Provides the unified before_run / after_run / forget / clear_all / search API.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agentic_memory.episodic.base import EpisodicBackend, Episode
from agentic_memory.semantic.base import SemanticBackend, Fact
from agentic_memory.procedural.base import ProceduralBackend, Procedure


# ---------------------------------------------------------------------------
# Backend factory helpers
# ---------------------------------------------------------------------------

def _build_episodic(backend: str, **kwargs) -> EpisodicBackend:
    if backend == "sqlite":
        from agentic_memory.episodic.sqlite_backend import SQLiteEpisodicBackend
        return SQLiteEpisodicBackend(db_path=kwargs.get("db_path", "./memory.db"))
    elif backend == "postgresql":
        from agentic_memory.episodic.postgres_backend import PostgreSQLEpisodicBackend
        return PostgreSQLEpisodicBackend(
            connection_string=kwargs["connection_string"]
        )
    raise ValueError(f"Unknown episodic backend: {backend!r}. Choose 'sqlite' or 'postgresql'.")


def _build_semantic(backend: str, **kwargs) -> SemanticBackend:
    if backend == "sqlite":
        from agentic_memory.semantic.sqlite_backend import SQLiteSemanticBackend
        return SQLiteSemanticBackend(db_path=kwargs.get("db_path", "./memory.db"))
    elif backend == "chromadb":
        from agentic_memory.semantic.chroma_backend import ChromaSemanticBackend
        return ChromaSemanticBackend(
            chroma_path=kwargs.get("chroma_path", "./chroma_db"),
            collection_name=kwargs.get("collection_name", "semantic_memory"),
        )
    elif backend == "pgvector":
        from agentic_memory.semantic.pgvector_backend import PgvectorSemanticBackend
        return PgvectorSemanticBackend(
            connection_string=kwargs["connection_string"]
        )
    raise ValueError(f"Unknown semantic backend: {backend!r}. Choose 'sqlite', 'chromadb', or 'pgvector'.")


def _build_procedural(backend: str, **kwargs) -> ProceduralBackend:
    if backend == "sqlite":
        from agentic_memory.procedural.sqlite_backend import SQLiteProceduralBackend
        return SQLiteProceduralBackend(db_path=kwargs.get("db_path", "./memory.db"))
    elif backend == "postgresql":
        from agentic_memory.procedural.postgres_backend import PostgreSQLProceduralBackend
        return PostgreSQLProceduralBackend(
            connection_string=kwargs["connection_string"]
        )
    raise ValueError(f"Unknown procedural backend: {backend!r}. Choose 'sqlite' or 'postgresql'.")


# ---------------------------------------------------------------------------
# Simple rule-based fact extractor (no LLM call required)
# ---------------------------------------------------------------------------

def _extract_facts(input_text: str, output_text: str) -> List[str]:
    """
    Extract key facts from a run's input/output using lightweight heuristics.

    This keeps the library self-contained (no OpenAI key needed).
    Looks for sentences containing preference/preference/learning signals.
    """
    preference_patterns = [
        r"(?:user|you|they)\s+prefer[s]?\s+.{5,80}",
        r"(?:user|you|they)\s+(?:like[s]?|want[s]?|need[s]?)\s+.{5,80}",
        r"(?:always|never|usually|typically)\s+.{5,80}",
        r"\.?\s*(?:note|remember|important)[:\s]+.{5,80}",
        r"(?:the\s+)?(?:api|service|system)\s+(?:requires?|expects?)\s+.{5,80}",
    ]
    facts: List[str] = []
    combined = f"{input_text} {output_text}"
    for pattern in preference_patterns:
        for match in re.finditer(pattern, combined, re.IGNORECASE):
            fact = match.group(0).strip().rstrip(".,;")
            if 10 < len(fact) < 200:
                facts.append(fact)
    unique_facts = []
    seen = set()
    for f in facts:
        if f not in seen:
            unique_facts.append(f)
            seen.add(f)
    return unique_facts[:5]


# ---------------------------------------------------------------------------
# Infer a task type tag from free-form input text
# ---------------------------------------------------------------------------

def _infer_task_type(input_text: str) -> str:
    """Map common input verbs to a normalised task_type string."""
    lower = input_text.lower()
    mapping = {
        "debug": "debugging",
        "fix": "debugging",
        "error": "debugging",
        "summar": "summarization",
        "report": "summarization",
        "write": "writing",
        "generat": "writing",
        "draft": "writing",
        "search": "information_retrieval",
        "find": "information_retrieval",
        "look up": "information_retrieval",
        "analyz": "analysis",
        "review": "analysis",
        "test": "testing",
        "deploy": "deployment",
        "refactor": "refactoring",
    }
    for keyword, task_type in mapping.items():
        if keyword in lower:
            return task_type
    return "general"


# ---------------------------------------------------------------------------
# MemoryManager
# ---------------------------------------------------------------------------

class MemoryManager:
    """
    Central orchestrator that manages episodic, semantic, and procedural memory.

    Args:
        episodic_backend:   'sqlite' (default) or 'postgresql'
        semantic_backend:   'chromadb' (default) or 'pgvector'
        procedural_backend: 'sqlite' (default) or 'postgresql'
        **kwargs:           Backend-specific options:
            - db_path (str): SQLite DB file path (default: './memory.db')
            - chroma_path (str): ChromaDB directory (default: './chroma_db')
            - collection_name (str): ChromaDB collection (default: 'semantic_memory')
            - connection_string (str): PostgreSQL DSN (required for pg backends)

    Example::

        memory = MemoryManager(
            episodic_backend="sqlite",
            semantic_backend="chromadb",
            procedural_backend="sqlite",
        )
        context = memory.before_run("Fix the login bug")
        # ... agent runs ...
        memory.after_run(input, output, steps)
    """

    def __init__(
        self,
        episodic_backend: str = "sqlite",
        semantic_backend: str = "sqlite",
        procedural_backend: str = "sqlite",
        **kwargs,
    ) -> None:
        self.episodic: EpisodicBackend = _build_episodic(episodic_backend, **kwargs)
        self.semantic: SemanticBackend = _build_semantic(semantic_backend, **kwargs)
        self.procedural: ProceduralBackend = _build_procedural(procedural_backend, **kwargs)
        self._current_run_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Primary lifecycle API
    # ------------------------------------------------------------------

    def before_run(self, user_input: str) -> Dict[str, Any]:
        """
        Fetch relevant memories before an agent run.

        Retrieves:
          - Top-3 similar past episodes
          - Top-5 relevant semantic facts
          - Best matching procedure for this task type

        Returns:
            A context dict with keys: 'episodes', 'facts', 'procedure',
            'run_id', and 'context_string' (formatted for prompt injection).
        """
        self._current_run_id = str(uuid.uuid4())

        episodes = self.episodic.get_similar_episodes(user_input, top_k=3)
        facts = self.semantic.search_facts(user_input, top_k=5)
        task_type = _infer_task_type(user_input)
        procedure = self.procedural.get_best_procedure(task_type)

        context_string = self._build_context_string(episodes, facts, procedure)

        return {
            "run_id": self._current_run_id,
            "task_type": task_type,
            "episodes": episodes,
            "facts": facts,
            "procedure": procedure,
            "context_string": context_string,
        }

    def after_run(
        self,
        input_text: str,
        output_text: str,
        steps: Optional[List[Dict[str, Any]]] = None,
        success: bool = True,
        task_type: Optional[str] = None,
    ) -> None:
        """
        Persist memories after an agent run completes.

        Saves:
          - Episode (input + output + tools used)
          - Extracted facts (from input/output heuristics)
          - Procedure (if steps are provided)

        Args:
            input_text:  The user's original input.
            output_text: The agent's final output.
            steps:       Optional list of tool-call dicts: [{tool, input, output}].
            success:     Whether the run succeeded (default True).
            task_type:   Optional task type override; inferred automatically if None.
        """
        run_id = self._current_run_id or str(uuid.uuid4())

        # 1. Episodic: save the run
        tools_used = [s.get("tool", "") for s in (steps or []) if s.get("tool")]
        self.episodic.save_episode(
            input_text=input_text,
            output_text=output_text,
            tools_used=tools_used,
        )

        # 2. Semantic: extract and save facts
        facts = _extract_facts(input_text, output_text)
        for fact in facts:
            self.semantic.save_fact(fact, source_run_id=run_id)

        # 3. Procedural: save step sequence if provided
        if steps:
            tt = task_type or _infer_task_type(input_text)
            self.procedural.save_procedure(
                task_type=tt,
                steps=steps,
                success=success,
                run_id=run_id,
            )

        self._current_run_id = None

    # ------------------------------------------------------------------
    # Manual fact learning
    # ------------------------------------------------------------------

    def learn(self, fact_text: str) -> Fact:
        """
        Manually add a fact to semantic memory.

        Example::

            memory.learn("User prefers Python over Node.js")
        """
        return self.semantic.save_fact(fact_text, source_run_id="manual")

    # ------------------------------------------------------------------
    # Forget / clear
    # ------------------------------------------------------------------

    def forget(self, memory_id: str, memory_type: str) -> bool:
        """
        Delete a specific memory by ID.

        Args:
            memory_id:   The UUID of the memory to delete.
            memory_type: One of 'episodic', 'semantic', 'procedural'.

        Returns:
            True if the memory was found and deleted.
        """
        if memory_type == "episodic":
            return self.episodic.delete_episode(memory_id)
        elif memory_type == "semantic":
            return self.semantic.delete_fact(memory_id)
        elif memory_type == "procedural":
            return self.procedural.delete_procedure(memory_id)
        raise ValueError(f"Unknown memory_type: {memory_type!r}")

    def clear_all(self) -> None:
        """Wipe all memories from all three stores."""
        self.episodic.clear()
        self.semantic.clear()
        self.procedural.clear()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Search across all three memory types simultaneously.

        Returns:
            Dict with keys: 'episodes', 'facts', 'procedures'.
        """
        episodes = self.episodic.get_similar_episodes(query, top_k=top_k)
        facts = self.semantic.search_facts(query, top_k=top_k)
        task_type = _infer_task_type(query)
        procedure = self.procedural.get_best_procedure(task_type)
        procedures = [procedure] if procedure else []
        return {
            "episodes": episodes,
            "facts": facts,
            "procedures": procedures,
        }

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, int]:
        """Return memory counts for all three stores."""
        return {
            "episodic": self.episodic.count(),
            "semantic": self.semantic.count(),
            "procedural": self.procedural.count(),
        }

    # ------------------------------------------------------------------
    # LangGraph wrapping
    # ------------------------------------------------------------------

    def wrap(self, agent):
        """
        Wrap a LangGraph agent with automatic memory hooks.

        The wrapped agent calls before_run before invoke and after_run
        after invoke — without modifying the original agent.

        Args:
            agent: Any LangGraph Runnable / CompiledGraph.

        Returns:
            A MemoryWrappedAgent proxy.
        """
        from agentic_memory.integrations.langgraph_wrapper import MemoryWrappedAgent
        return MemoryWrappedAgent(agent=agent, memory=self)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_context_string(
        self,
        episodes: List[Episode],
        facts: List[Fact],
        procedure: Optional[Procedure],
    ) -> str:
        parts = []
        if episodes:
            parts.append("=== Relevant Past Runs ===")
            parts.extend(ep.to_context_string() for ep in episodes)
        if facts:
            parts.append("\n=== Known Facts ===")
            parts.extend(f.to_context_string() for f in facts)
        if procedure:
            parts.append("\n=== Suggested Procedure ===")
            parts.append(procedure.to_context_string())
        return "\n".join(parts) if parts else ""
