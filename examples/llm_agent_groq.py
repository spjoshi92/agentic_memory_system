"""
Example: Using Agentic Memory with a real Groq LLM.

This demo shows how the memory system works with a real LLM.
Requires a GROQ_API_KEY environment variable.
Run it with: python examples/llm_agent_groq.py
"""

import sys
import os
from typing import Optional

# Make sure agentic_memory is importable when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from agentic_memory import MemoryManager
    load_dotenv() # Load from .env or examples/.env
except ImportError as e:
    print(f"Error: Missing dependencies or import error: {e}")
    print("Install with: pip install langchain-groq langchain-core agentic-memory python-dotenv")
    sys.exit(1)

def main():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY environment variable not set.")
        print("Get one at: https://console.groq.com/keys")
        return

    print("=" * 60)
    print("  Agentic Memory System — Groq LLM Demo")
    print("=" * 60)

    # 1. Initialize memory
    memory = MemoryManager(
        db_path="./groq_demo_memory.db",
        semantic_backend="sqlite" # Use pure SQLite for embeddings
    )

    # 2. Create the LLM
    llm = ChatGroq(
        api_key=api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0
    )

    # 3. Define a simple prompt that uses 'memory_context'
    # The MemoryManager wrapper injects memory into the 'memory_context' key.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Use the provided memory context if relevant.\n\nMemory Context:\n{memory_context}"),
        ("human", "{input}")
    ])

    # 4. Create the chain
    chain = prompt | llm

    # 5. Wrap the chain with MemoryManager
    # This automatically handles before_run (fetching) and after_run (saving)
    agent = memory.wrap(chain)

    def chat_loop():
        print("\nTypes 'quit', 'exit', or 'clear' to manage the session.")
        while True:
            try:
                user_input = input("\nYou: ").strip()
                if user_input.lower() in ("quit", "exit"):
                    break
                if user_input.lower() == "clear":
                    memory.clear_all()
                    print("Memory cleared.")
                    continue
                if not user_input:
                    continue

                # The wrapper will extract 'input', call memory.before_run,
                # inject 'memory_context', run the chain, and then call memory.after_run.
                response = agent.invoke({"input": user_input})
                
                # chain.invoke returns a message object by default
                if hasattr(response, "content"):
                    print(f"\nAI: {response.content}")
                else:
                    print(f"\nAI: {response}")

                # Show stats
                s = memory.stats()
                print(f"\n[Memory Stats: {s['episodic']} episodes, {s['semantic']} facts]")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")

    chat_loop()
    print("\nDemo complete.")

if __name__ == "__main__":
    main()
