"""Tests for the developer CLI (memory-cli)."""

import os
import pytest
from typer.testing import CliRunner

from agentic_memory.cli import app


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def env_vars(tmp_path):
    """Environment variables pointing to temp DB paths."""
    return {
        "MEMORY_EPISODIC_BACKEND": "sqlite",
        "MEMORY_SEMANTIC_BACKEND": "sqlite",
        "MEMORY_PROCEDURAL_BACKEND": "sqlite",
        "MEMORY_DB_PATH": str(tmp_path / "cli_memory.db"),
    }


def test_stats_empty(runner, env_vars):
    result = runner.invoke(app, ["stats"], env=env_vars)
    assert result.exit_code == 0
    assert "episodic" in result.output
    assert "semantic" in result.output
    assert "procedural" in result.output


def test_list_empty(runner, env_vars):
    result = runner.invoke(app, ["list"], env=env_vars)
    assert result.exit_code == 0
    assert "empty" in result.output


def test_search_empty(runner, env_vars):
    result = runner.invoke(app, ["search", "authentication bug"], env=env_vars)
    assert result.exit_code == 0
    assert "Searching" in result.output


def test_delete_nonexistent(runner, env_vars):
    result = runner.invoke(
        app, ["delete", "nonexistent-id", "--type", "episodic"], env=env_vars
    )
    assert result.exit_code == 1
    assert "Not found" in result.output


def test_list_with_type_filter(runner, env_vars):
    result = runner.invoke(app, ["list", "--type", "semantic"], env=env_vars)
    assert result.exit_code == 0


def test_stats_after_learn(runner, env_vars, tmp_path):
    """Add a fact then verify stats show 1 semantic memory."""
    from agentic_memory import MemoryManager
    memory = MemoryManager(
        episodic_backend="sqlite",
        semantic_backend="sqlite",
        procedural_backend="sqlite",
        db_path=env_vars["MEMORY_DB_PATH"],
    )
    memory.learn("User prefers Python")

    result = runner.invoke(app, ["stats"], env=env_vars)
    assert result.exit_code == 0
    assert "1" in result.output   # 1 semantic memory


def test_delete_existing_fact(runner, env_vars):
    """Save a fact then delete it via CLI."""
    from agentic_memory import MemoryManager
    memory = MemoryManager(
        episodic_backend="sqlite",
        semantic_backend="sqlite",
        procedural_backend="sqlite",
        db_path=env_vars["MEMORY_DB_PATH"],
    )
    fact = memory.learn("Delete me")

    result = runner.invoke(
        app, ["delete", fact.fact_id, "--type", "semantic"], env=env_vars
    )
    assert result.exit_code == 0
    assert "Deleted" in result.output
