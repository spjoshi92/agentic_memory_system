"""
Semantic Memory — ChromaDB Backend.

Stores facts as embeddings in a local ChromaDB collection.
Similarity search is handled natively by ChromaDB.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from agentic_memory.semantic.base import Fact, SemanticBackend
from agentic_memory.embeddings import get_embedding


class ChromaSemanticBackend(SemanticBackend):
    """
    ChromaDB-backed semantic memory store.

    Args:
        chroma_path: Directory where ChromaDB persists data (default: ./chroma_db).
        collection_name: ChromaDB collection name (default: semantic_memory).
    """

    def __init__(
        self,
        chroma_path: str = "./chroma_db",
        collection_name: str = "semantic_memory",
    ) -> None:
        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "chromadb is required for the ChromaDB backend. "
                "Install it with: pip install chromadb"
            )
        path = str(Path(chroma_path).expanduser().resolve())
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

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
        self._collection.add(
            ids=[fact.fact_id],
            embeddings=[embedding],
            documents=[fact_text],
            metadatas=[
                {
                    "fact_id": fact.fact_id,
                    "source_run_id": source_run_id or "",
                    "timestamp": fact.timestamp.isoformat(),
                }
            ],
        )
        return fact

    def delete_fact(self, fact_id: str) -> bool:
        try:
            self._collection.delete(ids=[fact_id])
            return True
        except Exception:
            return False

    def clear(self) -> None:
        # Delete and recreate the collection
        collection_name = self._collection.name
        self._client.delete_collection(collection_name)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search_facts(self, query: str, top_k: int = 5) -> List[Fact]:
        count = self.count()
        if count == 0:
            return []
        query_emb = get_embedding(query)
        results = self._collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "embeddings"],
        )
        facts = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            fact = Fact(
                fact_id=meta.get("fact_id", str(uuid.uuid4())),
                fact_text=doc,
                source_run_id=meta.get("source_run_id") or None,
                timestamp=datetime.fromisoformat(meta["timestamp"])
                if "timestamp" in meta
                else datetime.now(timezone.utc),
            )
            facts.append(fact)
        return facts

    def get_all_facts(self) -> List[Fact]:
        count = self.count()
        if count == 0:
            return []
        results = self._collection.get(
            include=["documents", "metadatas"]
        )
        facts = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            fact = Fact(
                fact_id=meta.get("fact_id", str(uuid.uuid4())),
                fact_text=doc,
                source_run_id=meta.get("source_run_id") or None,
                timestamp=datetime.fromisoformat(meta["timestamp"])
                if "timestamp" in meta
                else datetime.now(timezone.utc),
            )
            facts.append(fact)
        return facts

    def count(self) -> int:
        return self._collection.count()
