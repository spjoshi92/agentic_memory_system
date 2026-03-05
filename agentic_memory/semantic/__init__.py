"""Semantic memory subpackage."""

from agentic_memory.semantic.base import SemanticBackend, Fact
from agentic_memory.semantic.chroma_backend import ChromaSemanticBackend

__all__ = ["SemanticBackend", "Fact", "ChromaSemanticBackend"]
