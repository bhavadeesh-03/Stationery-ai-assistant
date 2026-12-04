"""
LangGraph workflow and intent routing for PaperNest AI Customer Support.

High-level graph flow:
    START -> route_intent -> agent -> (tool_calls? -> tools -> agent) -> END

Each customer session uses its own `thread_id` via `MemorySaver` so
conversations remain isolated.
"""

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from backend import database as db
from backend.agent.memory import create_checkpointer, get_thread_config
from backend.agent.prompts import SYSTEM_PROMPT
from backend.agent.state import AgentState
from backend.config import Settings
from backend.tools.order_tools import (
    PendingOrderStore,
    build_order_tools,
    is_explicit_confirmation,
    is_order_cancellation,
)
from backend.tools.product_tools import build_product_tools
from backend.tools.shop_tools import build_shop_tools

logger = logging.getLogger(__name__)

_ORDER_KEYWORDS = ("order", "buy", "purchase", "confirm", "place an order")
_PRODUCT_KEYWORDS = (
    "price",
    "cost",
    "stock",
    "available",
    "how many",
    "sell",
    "pen",
    "pens",
    "pencil",
    "pencils",
    "notebook",
    "notebooks",
    "journal",
    "eraser",
    "erasers",
    "ruler",
    "rulers",
    "highlighter",
    "highlighters",
    "catalogue",
    "catalog",
    "product",
    "products",
)
_FAQ_KEYWORDS = (
    "hour",
    "hours",
    "open",
    "opening",
    "close",
    "deliver",
    "delivery",
    "shipping",
    "return",
    "exchange",
    "refund",
    "payment",
    "upi",
    "card",
    "cash",
    "bulk",
    "policy",
)


def _has_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    """Match whole words/phrases so 'opening' doesn't match 'pen' and 'notebook' doesn't match 'book'."""
    return any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)


def classify_intent(message: str) -> str:
    """
    Classify the customer message into one of:
    'order', 'product', 'faq', or 'other'.
    """
    lowered = (message or "").lower()
    if _has_keyword(lowered, _ORDER_KEYWORDS):
        return "order"
    if _has_keyword(lowered, _PRODUCT_KEYWORDS):
        return "product"
    if _has_keyword(lowered, _FAQ_KEYWORDS):
        return "faq"
    return "other"


def build_agent_graph(
    settings: Settings,
    *,
    checkpointer: Any = None,
    llm: Any = None,
):
    """
    Compile the LangGraph workflow with PaperNest tools and session memory.

    Args:
        settings: Validated application settings.
        checkpointer: Optional LangGraph checkpointer (defaults to MemorySaver).
        llm: Optional chat model override (useful for unit testing without network).
    """
    tools = (
        build_product_tools(settings.database_path)
        + build_shop_tools(settings.chroma_dir)
        + build_order_tools(settings.database_path)
    )

    chat_model = llm or ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0,
    )
    llm_with_tools = chat_model.bind_tools(tools)

    def route_intent(state: AgentState) -> dict:
        """Identify the customer's high-level intent from their latest message."""
        latest_text = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                latest_text = str(msg.content)
                break
        return {"intent": classify_intent(latest_text)}

    def agent_node(state: AgentState) -> dict:
        """Invoke the Groq LLM with the system prompt and conversation history."""
        intent = state.get("intent", "other")
        system_msg = SystemMessage(
            content=f"{SYSTEM_PROMPT}\n\n[Detected customer intent: {intent}]"
        )
        response = llm_with_tools.invoke([system_msg, *state["messages"]])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        """Route to `tools` if the model requested a tool call, otherwise finish."""
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("route_intent", route_intent)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    graph.add_edge(START, "route_intent")
    graph.add_edge("route_intent", "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer or create_checkpointer())


class PaperNestAgent:
    """High-level wrapper around the compiled LangGraph workflow."""

    def __init__(self, settings: Settings, *, llm: Any = None) -> None:
        self.settings = settings
        self.checkpointer = create_checkpointer()
        self.pending_orders = PendingOrderStore()
        self.graph = build_agent_graph(
            settings,
            checkpointer=self.checkpointer,
            llm=llm,
        )

    def chat(self, message: str, thread_id: str) -> dict[str, Any]:
        """
        Process one customer message in an isolated session (`thread_id`).

        Handles deterministic order confirmation/cancellation before invoking
        the LLM so orders are only saved in SQLite after explicit confirmation.
        """
        cleaned_msg = (message or "").strip()
        if not cleaned_msg:
            raise ValueError("Message cannot be empty.")

        tid = thread_id.strip()
        config = get_thread_config(tid)

        # Deterministic order state machine: handle pending order confirmation/cancellation
        pending = self.pending_orders.get(tid)
        if pending is not None:
            if is_order_cancellation(cleaned_msg):
                self.pending_orders.clear(tid)
                return {
                    "answer": "Your pending order summary has been cancelled and was not saved. Let me know if you need anything else!",
                    "intent": "order",
                    "thread_id": tid,
                    "status": "ok",
                    "order": None,
                }
            if is_explicit_confirmation(cleaned_msg):
                # Clear immediately to prevent duplicate orders on repeated requests
                self.pending_orders.clear(tid)
                try:
                    saved_order = db.create_confirmed_order_atomic(
                        self.settings.database_path,
                        thread_id=tid,
                        product_id=int(pending["product_id"]),
                        quantity=int(pending["quantity"]),
                        customer_name=str(pending["customer_name"]),
                        customer_contact=str(pending["customer_contact"]),
                    )
                    demo_note = " (Demo Data)" if pending.get("is_demo") else ""
                    return {
                        "answer": (
                            f"Order confirmed and saved! Your Order ID is #{saved_order.id}.\n"
                            f"Item: {saved_order.product_name}{demo_note} x {saved_order.quantity}\n"
                            f"Total: Rs. {saved_order.total_price:.2f}\n"
                            f"Customer: {saved_order.customer_name} ({saved_order.customer_contact})"
                        ),
                        "intent": "order",
                        "thread_id": tid,
                        "status": "ok",
                        "order": saved_order.model_dump(),
                    }
                except Exception as exc:
                    logger.exception("Failed to save confirmed order for thread_id=%s", tid)
                    return {
                        "answer": f"I could not save your order: {exc}. Your order was NOT placed.",
                        "intent": "order",
                        "thread_id": tid,
                        "status": "error",
                        "order": None,
                    }

        try:
            result = self.graph.invoke(
                {"messages": [HumanMessage(content=cleaned_msg)]},
                config=config,
            )
            messages = result.get("messages", [])
            answer = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    answer = str(msg.content)
                    break

            new_pending = self._extract_latest_pending_order(messages)
            if new_pending is not None:
                self.pending_orders.set(tid, new_pending)

            return {
                "answer": self._format_customer_answer(answer),
                "intent": result.get("intent", "other"),
                "thread_id": tid,
                "status": "ok",
                "order": {"status": "pending_confirmation", **new_pending} if new_pending else None,
            }
        except Exception:
            logger.exception("Error while running PaperNestAgent for thread_id=%s", tid)
            return {
                "answer": "Sorry, I ran into a temporary issue while processing your request. Please try again or contact the shop owner.",
                "intent": "other",
                "thread_id": tid,
                "status": "error",
                "order": None,
            }

    @staticmethod
    def _format_customer_answer(text: str) -> str:
        """Normalize excessive blank lines so replies stay crisp in the chat UI."""
        cleaned = (text or "").strip()
        if not cleaned:
            return "I could not generate a response. Please try again."
        return re.sub(r"\n{3,}", "\n\n", cleaned)

    @staticmethod
    def _extract_latest_pending_order(messages: list[Any]) -> dict[str, Any] | None:
        """Inspect recent tool messages for a valid `prepare_order_summary` payload."""
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") == "prepare_order_summary":
                try:
                    payload = json.loads(str(msg.content))
                    if payload.get("valid") and payload.get("summary"):
                        return payload["summary"]
                except (json.JSONDecodeError, TypeError):
                    continue
        return None
