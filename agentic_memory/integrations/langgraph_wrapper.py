"""
LangGraph Integration — MemoryWrappedAgent.

Wraps any LangGraph Runnable/CompiledGraph to automatically call
memory.before_run() and memory.after_run() without touching the agent.

Usage::

    memory = MemoryManager(...)
    my_agent = build_my_langgraph_agent()
    my_agent = memory.wrap(my_agent)

    # Now every invoke/stream call automatically uses memory
    result = my_agent.invoke({"input": "Fix the bug"})
"""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, Iterator, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_memory.manager import MemoryManager

_INPUT_KEY = "input"  # default dict key that holds the user's text input
_MEMORY_KEY = "memory_context"  # injected into agent input dict


class MemoryWrappedAgent:
    """
    A transparent proxy around any LangGraph agent that injects memory.

    This class mirrors the LangGraph Runnable interface:
      - invoke / ainvoke
      - stream / astream

    Memory is injected into the agent's input dict under the key
    'memory_context'. The agent can optionally read this key.
    For agents that don't read it, it is silently ignored.
    """

    def __init__(self, agent: Any, memory: "MemoryManager") -> None:
        self._agent = agent
        self._memory = memory
        # Copy over any attributes (e.g. .name, .config_schema)
        self.__wrapped__ = agent

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_input_text(self, agent_input: Any) -> str:
        """Best-effort extraction of a text string from the agent input."""
        if isinstance(agent_input, str):
            return agent_input
        if isinstance(agent_input, dict):
            for key in (_INPUT_KEY, "messages", "question", "query", "prompt"):
                if key in agent_input:
                    val = agent_input[key]
                    if isinstance(val, str):
                        return val
                    if isinstance(val, list) and val:
                        # Handle LangChain message list
                        last = val[-1]
                        if hasattr(last, "content"):
                            return str(last.content)
                        return str(last)
        return str(agent_input)

    def _inject_context(self, agent_input: Any, context: Dict[str, Any]) -> Any:
        """Inject the memory context into the agent input dict."""
        context_str = context.get("context_string", "")
        
        if isinstance(agent_input, dict):
            enriched = dict(agent_input)
            enriched[_MEMORY_KEY] = context_str
            return enriched
        
        # Non-dict input: wrap it
        return {_INPUT_KEY: agent_input, _MEMORY_KEY: context_str}

    def _extract_steps_from_output(self, output: Any) -> list:
        """Extract tool call steps from agent output if available."""
        steps = []
        if isinstance(output, dict):
            # LangGraph often returns intermediate_steps
            raw_steps = output.get("intermediate_steps", [])
            for step in raw_steps:
                if isinstance(step, (list, tuple)) and len(step) >= 2:
                    action, observation = step[0], step[1]
                    tool_name = getattr(action, "tool", None) or str(action)
                    tool_input = getattr(action, "tool_input", "") or ""
                    steps.append({
                        "tool": tool_name,
                        "input": str(tool_input)[:500],
                        "output": str(observation)[:500],
                    })
        return steps

    def _extract_output_text(self, output: Any) -> str:
        """Best-effort extraction of final answer text from agent output."""
        if isinstance(output, str):
            return output
        if isinstance(output, dict):
            for key in ("output", "answer", "result", "response", "content"):
                if key in output:
                    return str(output[key])
        return str(output)

    # ------------------------------------------------------------------
    # Synchronous API
    # ------------------------------------------------------------------

    def invoke(self, agent_input: Any, config: Optional[Dict] = None, **kwargs) -> Any:
        """Invoke the agent with automatic memory injection and saving."""
        input_text = self._extract_input_text(agent_input)

        # Pre-run: fetch memories
        context = self._memory.before_run(input_text)
        enriched_input = self._inject_context(agent_input, context)

        # Run agent
        if config is not None:
            output = self._agent.invoke(enriched_input, config, **kwargs)
        else:
            output = self._agent.invoke(enriched_input, **kwargs)

        # Post-run: save memories
        output_text = self._extract_output_text(output)
        steps = self._extract_steps_from_output(output)
        self._memory.after_run(
            input_text=input_text,
            output_text=output_text,
            steps=steps,
            task_type=context.get("task_type"),
        )
        return output

    def stream(
        self, agent_input: Any, config: Optional[Dict] = None, **kwargs
    ) -> Iterator[Any]:
        """Stream agent output with memory hooks."""
        input_text = self._extract_input_text(agent_input)
        context = self._memory.before_run(input_text)
        enriched_input = self._inject_context(agent_input, context)

        chunks = []
        if config is not None:
            gen = self._agent.stream(enriched_input, config, **kwargs)
        else:
            gen = self._agent.stream(enriched_input, **kwargs)

        for chunk in gen:
            chunks.append(chunk)
            yield chunk

        # Save after streaming is complete
        output_text = self._extract_output_text(chunks[-1] if chunks else {})
        self._memory.after_run(
            input_text=input_text,
            output_text=output_text,
            task_type=context.get("task_type"),
        )

    # ------------------------------------------------------------------
    # Async API
    # ------------------------------------------------------------------

    async def ainvoke(
        self, agent_input: Any, config: Optional[Dict] = None, **kwargs
    ) -> Any:
        """Async invoke with memory hooks."""
        input_text = self._extract_input_text(agent_input)
        context = self._memory.before_run(input_text)
        enriched_input = self._inject_context(agent_input, context)

        if config is not None:
            output = await self._agent.ainvoke(enriched_input, config, **kwargs)
        else:
            output = await self._agent.ainvoke(enriched_input, **kwargs)

        output_text = self._extract_output_text(output)
        steps = self._extract_steps_from_output(output)
        self._memory.after_run(
            input_text=input_text,
            output_text=output_text,
            steps=steps,
            task_type=context.get("task_type"),
        )
        return output

    async def astream(
        self, agent_input: Any, config: Optional[Dict] = None, **kwargs
    ) -> AsyncIterator[Any]:
        """Async stream with memory hooks."""
        input_text = self._extract_input_text(agent_input)
        context = self._memory.before_run(input_text)
        enriched_input = self._inject_context(agent_input, context)

        chunks = []
        if config is not None:
            gen = self._agent.astream(enriched_input, config, **kwargs)
        else:
            gen = self._agent.astream(enriched_input, **kwargs)

        async for chunk in gen:
            chunks.append(chunk)
            yield chunk

        output_text = self._extract_output_text(chunks[-1] if chunks else {})
        self._memory.after_run(
            input_text=input_text,
            output_text=output_text,
            task_type=context.get("task_type"),
        )

    # ------------------------------------------------------------------
    # Passthrough attribute access
    # ------------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        return getattr(self._agent, name)

    def __repr__(self) -> str:
        return f"MemoryWrappedAgent(agent={self._agent!r})"
