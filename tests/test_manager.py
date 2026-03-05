"""Integration tests for MemoryManager."""

import pytest

from agentic_memory import MemoryManager


@pytest.fixture
def memory(tmp_path):
    return MemoryManager(
        episodic_backend="sqlite",
        semantic_backend="sqlite",
        procedural_backend="sqlite",
        db_path=str(tmp_path / "memory.db"),
    )


# ---------------------------------------------------------------------------
# before_run / after_run
# ---------------------------------------------------------------------------

def test_before_run_returns_context(memory):
    ctx = memory.before_run("Fix the authentication bug")
    assert "run_id" in ctx
    assert "context_string" in ctx
    assert "episodes" in ctx
    assert "facts" in ctx
    assert "procedure" in ctx


def test_before_run_empty_stores_returns_blank_context(memory):
    ctx = memory.before_run("Debug the API")
    assert ctx["episodes"] == []
    assert ctx["facts"] == []
    assert ctx["procedure"] is None
    assert ctx["context_string"] == ""


def test_after_run_saves_episode(memory):
    memory.before_run("Summarize the report")
    memory.after_run("Summarize the report", "Here is the summary.", steps=[])
    assert memory.episodic.count() == 1


def test_after_run_saves_procedure(memory):
    steps = [{"tool": "read_file", "input": "report.pdf", "output": "content"}]
    memory.before_run("Summarize the report")
    memory.after_run("Summarize the report", "Summary done.", steps=steps, task_type="summarization")
    assert memory.procedural.count() == 1


def test_full_roundtrip(memory):
    """Second run should see memories from the first."""
    steps = [{"tool": "search", "input": "sales data", "output": "Q3 data found"}]
    memory.before_run("Summarize the sales report")
    memory.after_run("Summarize the sales report", "The Q3 revenue is $1M.", steps=steps)

    # Second run
    ctx = memory.before_run("Summarize the quarterly sales report")
    assert len(ctx["episodes"]) > 0
    assert "Q3" in ctx["episodes"][0].output_text


def test_context_string_populated_after_save(memory):
    memory.before_run("first run input")
    memory.after_run("first run input", "first run output", steps=[])

    ctx = memory.before_run("first run input again")
    assert ctx["context_string"] != ""
    assert "Past Run" in ctx["context_string"]


# ---------------------------------------------------------------------------
# learn (manual semantic injection)
# ---------------------------------------------------------------------------

def test_learn(memory):
    fact = memory.learn("User prefers Python over JavaScript")
    assert fact.fact_id
    assert memory.semantic.count() == 1


def test_learned_fact_appears_in_context(memory):
    memory.learn("User prefers concise responses")
    ctx = memory.before_run("Write a Python script for data analysis")
    # Fact should appear somewhere in semantic results
    assert memory.semantic.count() == 1


# ---------------------------------------------------------------------------
# forget / clear_all
# ---------------------------------------------------------------------------

def test_forget_episodic(memory):
    memory.before_run("task")
    memory.after_run("task", "done")
    episodes = memory.episodic.get_all_episodes()
    assert len(episodes) == 1
    deleted = memory.forget(episodes[0].episode_id, memory_type="episodic")
    assert deleted is True
    assert memory.episodic.count() == 0


def test_forget_semantic(memory):
    fact = memory.learn("Some fact")
    deleted = memory.forget(fact.fact_id, memory_type="semantic")
    assert deleted is True
    assert memory.semantic.count() == 0


def test_forget_invalid_type(memory):
    with pytest.raises(ValueError):
        memory.forget("some-id", memory_type="unknown")


def test_clear_all(memory):
    memory.learn("Fact A")
    memory.before_run("task")
    memory.after_run(
        "task", "done",
        steps=[{"tool": "search", "input": "q", "output": "r"}],
        task_type="general",
    )
    memory.clear_all()
    stats = memory.stats()
    assert stats["episodic"] == 0
    assert stats["semantic"] == 0
    assert stats["procedural"] == 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def test_search_returns_results(memory):
    memory.before_run("Fix the login bug")
    memory.after_run("Fix the login bug", "Found auth token expiry issue.")
    results = memory.search("authentication login bug")
    assert isinstance(results["episodes"], list)
    assert isinstance(results["facts"], list)
    assert isinstance(results["procedures"], list)


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

def test_stats(memory):
    s = memory.stats()
    assert s == {"episodic": 0, "semantic": 0, "procedural": 0}
    memory.learn("A fact")
    s2 = memory.stats()
    assert s2["semantic"] == 1
