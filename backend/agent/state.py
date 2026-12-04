"""
LangGraph state definition for the PaperNest AI assistant.

`AgentState` is the shared dictionary passed between nodes in the LangGraph
workflow. Using `add_messages` tells LangGraph to append new messages to the
conversation history rather than overwriting previous turns.
"""

from typing import Annotated, Any, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State tracked across turns for a single customer conversation thread."""

    messages: Annotated[list[AnyMessage], add_messages]
    intent: str
    pending_order: dict[str, Any] | None
