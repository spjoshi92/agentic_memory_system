"""
Example: Using Agentic Memory with a Mock LangGraph Agent.

This demo shows the full memory lifecycle without requiring any API keys.
Run it with: python examples/example_agent.py
"""

import sys
import os

# Make sure agentic_memory is importable when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentic_memory import MemoryManager


# ---------------------------------------------------------------------------
# A minimal mock agent that simulates a LangGraph CompiledGraph
# ---------------------------------------------------------------------------

class MockLangGraphAgent:
    """A mock agent that simply echoes back a response."""

    def invoke(self, inputs: dict) -> dict:
        user_input = inputs.get("input", "")
        memory_ctx = inputs.get("memory_context", "")

        if memory_ctx:
            print("\n[Agent received memory context]")
            print(memory_ctx[:500] + ("..." if len(memory_ctx) > 500 else ""))

        return {
            "input": user_input,
            "output": f"Processed: '{user_input}'. Used tools: search, read_file.",
            "intermediate_steps": [
                (MockAction("search", "relevant data"), "Data found in DB"),
                (MockAction("read_file", "report.csv"), "Report content loaded"),
            ],
        }


class MockAction:
    def __init__(self, tool, tool_input):
        self.tool = tool
        self.tool_input = tool_input


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Agentic Memory System — Demo")
    print("=" * 60)

    # Initialize memory with pure SQLite (no external DBs/keys needed)
    memory = MemoryManager(
        episodic_backend="sqlite",
        semantic_backend="sqlite",
        procedural_backend="sqlite",
        db_path="./demo_memory.db",
    )

    # Manually inject some facts
    print("\n[1] Teaching the agent facts...")
    memory.learn("User prefers Python scripts over Bash")
    memory.learn("The production database runs on PostgreSQL 15")
    memory.learn("Reports should always include an executive summary")
    print("    + 3 facts added to semantic memory")

    # Wrap a mock agent
    agent = memory.wrap(MockLangGraphAgent())

    # ---- Run 1 ----
    print("\n[2] Run 1: Summarize the sales report")
    result = agent.invoke({"input": "Summarize the quarterly sales report"})
    print(f"    Agent output: {result['output']}")

    # ---- Run 2 ----
    print("\n[3] Run 2: Same task — agent should recall previous run")
    result = agent.invoke({"input": "Summarize the quarterly sales report again"})
    print(f"    Agent output: {result['output']}")

    # ---- Stats ----
    print("\n[4] Memory stats:")
    s = memory.stats()
    print(f"    {s['episodic']} episodic  |  {s['semantic']} semantic  |  {s['procedural']} procedural")

    # ---- Search ----
    print("\n[5] Searching for 'sales report'...")
    results = memory.search("sales report")
    print(f"    Found {len(results['episodes'])} episodes, {len(results['facts'])} facts")

    # ---- Forget ----
    print("\n[6] Forgetting first episode...")
    first_ep = memory.episodic.get_all_episodes()[0]
    memory.forget(first_ep.episode_id, memory_type="episodic")
    s2 = memory.stats()
    print(f"    Episodic count after forget: {s2['episodic']}")

    # ---- Clear all ----
    print("\n[7] Clearing all memories...")
    memory.clear_all()
    s3 = memory.stats()
    print(f"    Final stats: {s3}")

    print("\n" + "=" * 60)
    print("  Demo complete! Try the CLI:")
    print("    memory-cli stats")
    print("    memory-cli list")
    print("    memory-cli search 'sales'")
    print("=" * 60)


if __name__ == "__main__":
    main()
