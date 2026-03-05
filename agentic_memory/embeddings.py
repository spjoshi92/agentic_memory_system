"""
Embedding utilities using sentence-transformers.
Uses all-MiniLM-L6-v2 (fast, local, no API key needed).
"""

from __future__ import annotations

import numpy as np
from functools import lru_cache
from typing import List


@lru_cache(maxsize=1)
def _get_model():
    """Lazily load the embedding model (cached after first call)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def get_embedding(text: str) -> List[float]:
    """Return a 384-dimensional embedding for the given text."""
    model = _get_model()
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def rank_by_similarity(
    query_embedding: List[float],
    candidates: list,
    embedding_fn,
    top_k: int = 5,
) -> list:
    """
    Rank a list of candidate objects by cosine similarity to query_embedding.
    
    Args:
        query_embedding: The embedding to compare against.
        candidates: List of objects.
        embedding_fn: Callable that returns a List[float] given a candidate object.
        top_k: Number of top results to return.
    
    Returns:
        Top-k candidates sorted by descending similarity.
    """
    scored = []
    for item in candidates:
        emb = embedding_fn(item)
        score = cosine_similarity(query_embedding, emb)
        scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]
