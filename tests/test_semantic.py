"""Tests for SemanticMemory (ChromaDB backend)."""

import pytest
import tempfile

from agentic_memory.semantic.chroma_backend import ChromaSemanticBackend


@pytest.fixture
def backend(tmp_path):
    return ChromaSemanticBackend(
        chroma_path=str(tmp_path / "chroma"),
        collection_name="test_semantic",
    )


def test_save_and_count(backend):
    assert backend.count() == 0
    fact = backend.save_fact("User prefers Python over Node.js")
    assert fact.fact_id
    assert backend.count() == 1


def test_search_returns_relevant_fact(backend):
    backend.save_fact("User prefers Python over Node.js")
    backend.save_fact("The API endpoint is /api/v2/users")
    backend.save_fact("Always use type hints in function signatures")
    results = backend.search_facts("what programming language", top_k=1)
    assert len(results) == 1
    assert "python" in results[0].fact_text.lower()


def test_search_empty_store(backend):
    results = backend.search_facts("anything", top_k=5)
    assert results == []


def test_get_all_facts(backend):
    backend.save_fact("Fact A")
    backend.save_fact("Fact B")
    all_facts = backend.get_all_facts()
    assert len(all_facts) == 2


def test_delete_fact(backend):
    fact = backend.save_fact("Delete me")
    assert backend.count() == 1
    deleted = backend.delete_fact(fact.fact_id)
    assert deleted is True
    assert backend.count() == 0


def test_clear(backend):
    backend.save_fact("A")
    backend.save_fact("B")
    backend.clear()
    assert backend.count() == 0


def test_source_run_id_preserved(backend):
    backend.save_fact("Fact with run ID", source_run_id="run-abc-123")
    all_facts = backend.get_all_facts()
    assert all_facts[0].source_run_id == "run-abc-123"
