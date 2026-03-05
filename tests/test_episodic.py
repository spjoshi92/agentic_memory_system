"""Tests for EpisodicMemory (SQLite backend)."""

import os
import tempfile
import pytest
from datetime import datetime, timezone, timedelta

from agentic_memory.episodic.sqlite_backend import SQLiteEpisodicBackend


@pytest.fixture
def backend(tmp_path):
    db = str(tmp_path / "test_episodic.db")
    return SQLiteEpisodicBackend(db_path=db)


def test_save_and_count(backend):
    assert backend.count() == 0
    ep = backend.save_episode("Hello world", "Hi there", tools_used=["search"])
    assert ep.episode_id
    assert backend.count() == 1


def test_save_stores_embedding(backend):
    ep = backend.save_episode("test input", "test output")
    assert ep.embedding is not None
    assert len(ep.embedding) == 384


def test_get_all_episodes(backend):
    backend.save_episode("Input A", "Output A")
    backend.save_episode("Input B", "Output B")
    episodes = backend.get_all_episodes()
    assert len(episodes) == 2


def test_get_similar_episodes_returns_top_k(backend):
    backend.save_episode("Summarize sales report", "Here is the summary")
    backend.save_episode("Fix the login bug", "Found the issue in auth.py")
    backend.save_episode("Deploy to production", "Deployed successfully")
    results = backend.get_similar_episodes("sales summary", top_k=1)
    assert len(results) == 1
    assert "sales" in results[0].input_text.lower() or "summary" in results[0].output_text.lower()


def test_get_similar_episodes_empty(backend):
    results = backend.get_similar_episodes("anything", top_k=3)
    assert results == []


def test_delete_episode(backend):
    ep = backend.save_episode("Delete me", "Response")
    assert backend.count() == 1
    deleted = backend.delete_episode(ep.episode_id)
    assert deleted is True
    assert backend.count() == 0


def test_delete_nonexistent(backend):
    result = backend.delete_episode("does-not-exist")
    assert result is False


def test_delete_old_episodes(backend):
    # Save one old episode and one recent episode
    old_ep = backend.save_episode("Old task", "Old result")
    # Manually update the timestamp to be > 2 days old
    import sqlite3, json
    conn = sqlite3.connect(backend._db_path)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    conn.execute(
        "UPDATE episodes SET timestamp = ? WHERE episode_id = ?",
        (old_ts, old_ep.episode_id),
    )
    conn.commit()
    conn.close()

    backend.save_episode("Recent task", "Recent result")
    deleted_count = backend.delete_old_episodes(days=2)
    assert deleted_count == 1
    assert backend.count() == 1


def test_clear(backend):
    backend.save_episode("A", "B")
    backend.save_episode("C", "D")
    backend.clear()
    assert backend.count() == 0


def test_tools_used_roundtrip(backend):
    ep = backend.save_episode("Run tools", "Done", tools_used=["search", "calculator", "browser"])
    all_eps = backend.get_all_episodes()
    assert all_eps[0].tools_used == ["search", "calculator", "browser"]
