"""Tests for the LangGraph MemoryWrappedAgent."""

import pytest
from unittest.mock import MagicMock, patch

from agentic_memory import MemoryManager
from agentic_memory.integrations.langgraph_wrapper import MemoryWrappedAgent


@pytest.fixture
def memory(tmp_path):
    return MemoryManager(
        episodic_backend="sqlite",
        semantic_backend="sqlite",
        procedural_backend="sqlite",
        db_path=str(tmp_path / "memory.db"),
    )


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.invoke.return_value = {"output": "This is the agent response."}
    return agent


def test_wrap_returns_wrapped_agent(memory, mock_agent):
    wrapped = memory.wrap(mock_agent)
    assert isinstance(wrapped, MemoryWrappedAgent)


def test_invoke_calls_underlying_agent(memory, mock_agent):
    wrapped = memory.wrap(mock_agent)
    result = wrapped.invoke({"input": "Fix the bug"})
    assert mock_agent.invoke.called
    assert result == {"output": "This is the agent response."}


def test_invoke_injects_memory_context(memory, mock_agent):
    """After one run, the second run should inject memory context."""
    wrapped = memory.wrap(mock_agent)
    # First run
    wrapped.invoke({"input": "Debug the auth error"})
    assert memory.episodic.count() == 1

    # Second run — should get context injected
    wrapped.invoke({"input": "Debug the auth error again"})
    # The underlying agent should have been called twice
    assert mock_agent.invoke.call_count == 2
    # Second call should have memory_context injected
    second_call_arg = mock_agent.invoke.call_args_list[1][0][0]
    assert "memory_context" in second_call_arg


def test_invoke_saves_episode_after_run(memory, mock_agent):
    wrapped = memory.wrap(mock_agent)
    assert memory.episodic.count() == 0
    wrapped.invoke({"input": "Summarize the report"})
    assert memory.episodic.count() == 1


def test_invoke_with_steps_saves_procedure(memory):
    agent = MagicMock()
    steps = [
        MagicMock(tool="search", tool_input="bug report"),
        MagicMock(tool="read_file", tool_input="debug.py"),
    ]
    agent.invoke.return_value = {
        "output": "Fixed the bug",
        "intermediate_steps": [(steps[0], "found"), (steps[1], "analysed")],
    }
    wrapped = memory.wrap(agent)
    wrapped.invoke({"input": "Debug the memory leak"})
    assert memory.procedural.count() == 1


def test_stream_yields_chunks(memory):
    agent = MagicMock()
    agent.stream.return_value = iter([{"output": "chunk1"}, {"output": "final"}])
    wrapped = memory.wrap(agent)
    chunks = list(wrapped.stream({"input": "Do something"}))
    assert len(chunks) == 2
    assert memory.episodic.count() == 1


def test_attribute_passthrough(memory, mock_agent):
    mock_agent.name = "my_agent"
    wrapped = memory.wrap(mock_agent)
    assert wrapped.name == "my_agent"


def test_string_input_works(memory, mock_agent):
    wrapped = memory.wrap(mock_agent)
    result = wrapped.invoke("Just a plain string input")
    assert result == {"output": "This is the agent response."}


def test_clear_all_resets_after_runs(memory, mock_agent):
    wrapped = memory.wrap(mock_agent)
    wrapped.invoke({"input": "task one"})
    wrapped.invoke({"input": "task two"})
    assert memory.episodic.count() == 2
    memory.clear_all()
    assert memory.episodic.count() == 0
