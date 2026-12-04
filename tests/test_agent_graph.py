"""Tests for Module E: LangGraph routing, tool execution, and thread isolation."""

from pathlib import Path
from langchain_core.messages import AIMessage
import pytest

from backend.agent.graph import PaperNestAgent, classify_intent
from backend.config import BASE_DIR, Settings
from backend.database import init_db, seed_products_from_csv
from backend.rag.ingest import ingest_faq


class FakeChatModel:
    """
    Deterministic mock chat model that simulates LangChain tool calling
    and remembers conversation history passed in `messages`.
    """

    def __init__(self, *, raise_error: bool = False) -> None:
        self.raise_error = raise_error

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.raise_error:
            raise RuntimeError("Simulated Groq API outage (secret=gsk_should_never_leak)")

        last_msg = messages[-1]
        # If the last message is a ToolMessage, summarize it for the user
        if last_msg.type == "tool":
            return AIMessage(content=f"Grounded reply based on tool: {last_msg.content}")

        user_text = str(last_msg.content).lower()
        if "remember" in user_text or "my name" in user_text:
            # Check earlier human messages in THIS thread's history
            earlier = [str(m.content) for m in messages if m.type == "human"]
            return AIMessage(content=f"Thread history count={len(earlier)} | texts={earlier}")

        if "price" in user_text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_price_1",
                        "name": "get_product_price",
                        "args": {"product_id_or_name": "Classic Ruled Notebook (A5)"},
                    }
                ],
            )

        return AIMessage(content="Hello from PaperNest! How can I help?")


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings, SQLite DB, and ChromaDB for graph tests."""
    db_path = tmp_path / "graph_test.db"
    chroma_dir = tmp_path / "chroma_graph_test"
    init_db(db_path)
    seed_products_from_csv(db_path, BASE_DIR / "data" / "products.csv")
    ingest_faq(BASE_DIR / "data" / "shop_faq.csv", chroma_dir)
    return Settings(
        groq_api_key="gsk_dummy_key",
        groq_model="llama-3.3-70b-versatile",
        database_path=db_path,
        chroma_dir=chroma_dir,
        data_dir=BASE_DIR / "data",
    )


def test_classify_intent_routes_expected_categories() -> None:
    """Intent classifier distinguishes order, product, faq, and other messages."""
    assert classify_intent("I want to order three notebooks") == "order"
    assert classify_intent("What is the price of blue pens?") == "product"
    assert classify_intent("What are your opening hours?") == "faq"
    assert classify_intent("Hello there!") == "other"


def test_graph_executes_tool_loop_and_returns_grounded_answer(test_settings: Settings) -> None:
    """Agent routes to ToolNode when tool_calls are returned and summarizes tool output."""
    agent = PaperNestAgent(test_settings, llm=FakeChatModel())
    res = agent.chat("What is the price of this notebook?", thread_id="session-1")

    assert res["status"] == "ok"
    assert res["intent"] == "product"
    assert "120.0" in res["answer"]


def test_separate_thread_ids_do_not_share_history(test_settings: Settings) -> None:
    """Different thread_ids have isolated memory; same thread_id retains history."""
    agent = PaperNestAgent(test_settings, llm=FakeChatModel())

    agent.chat("Hi, I like blue pens.", thread_id="alice-thread")
    alice_res = agent.chat("What do you remember from my messages?", thread_id="alice-thread")
    bob_res = agent.chat("What do you remember from my messages?", thread_id="bob-thread")

    assert "Thread history count=2" in alice_res["answer"]
    assert "blue pens" in alice_res["answer"]
    assert "Thread history count=1" in bob_res["answer"]
    assert "blue pens" not in bob_res["answer"]


def test_agent_error_returns_safe_message_without_leaking_secrets(test_settings: Settings) -> None:
    """Internal LLM exceptions produce a safe error message with no secret leakage."""
    agent = PaperNestAgent(test_settings, llm=FakeChatModel(raise_error=True))
    res = agent.chat("Do you have blue pens?", thread_id="err-thread")

    assert res["status"] == "error"
    assert "gsk_should_never_leak" not in res["answer"]
    assert "temporary issue" in res["answer"]
