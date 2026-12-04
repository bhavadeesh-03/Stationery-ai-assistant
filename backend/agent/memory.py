"""
Session-isolated conversation memory for the PaperNest prototype.

Uses LangGraph's `MemorySaver` keyed by `thread_id` so different browser
sessions never share conversation history.

IMPORTANT LIMITATION:
`MemorySaver` stores conversation state in RAM only. All conversation history
is lost when the FastAPI backend restarts. This is NOT persistent storage.
"""

from langgraph.checkpoint.memory import MemorySaver


def create_checkpointer() -> MemorySaver:
    """Create an in-memory LangGraph checkpointer (non-persistent prototype)."""
    return MemorySaver()


def get_thread_config(thread_id: str) -> dict:
    """Build the LangGraph runnable config for an isolated customer session."""
    cleaned = (thread_id or "").strip()
    if not cleaned:
        raise ValueError("thread_id must be a non-empty string.")
    return {"configurable": {"thread_id": cleaned}}
