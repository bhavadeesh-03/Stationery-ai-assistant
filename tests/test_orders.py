"""Tests for Module F: deterministic order state machine and safe SQLite saving."""

from pathlib import Path
from langchain_core.messages import AIMessage
import pytest

from backend import database as db
from backend.agent.graph import PaperNestAgent
from backend.config import BASE_DIR, Settings
from backend.rag.ingest import ingest_faq
from backend.tools.order_tools import is_explicit_confirmation, validate_pending_order


class OrderFlowMockLLM:
    """Mock LLM that simulates product price lookups and preparing an order summary."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        last = messages[-1]
        if last.type == "tool":
            return AIMessage(content=f"Summary ready: {last.content}. Please confirm to place your order.")

        text = str(last.content).lower()
        if "price" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_p1",
                        "name": "get_product_price",
                        "args": {"product_id_or_name": "Classic Ruled Notebook (A5)"},
                    }
                ],
            )
        if "order" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_o1",
                        "name": "prepare_order_summary",
                        "args": {
                            "product_id_or_name": "Classic Ruled Notebook (A5)",
                            "quantity": 3,
                            "customer_name": "Asha",
                            "customer_contact": "9876543210",
                        },
                    }
                ],
            )
        return AIMessage(content="How can I help with your order?")


@pytest.fixture()
def order_settings(tmp_path: Path) -> Settings:
    """Isolated DB and ChromaDB for Module F order tests."""
    db_path = tmp_path / "orders_test.db"
    chroma_dir = tmp_path / "chroma_orders_test"
    db.init_db(db_path)
    db.seed_products_from_csv(db_path, BASE_DIR / "data" / "products.csv")
    ingest_faq(BASE_DIR / "data" / "shop_faq.csv", chroma_dir)
    return Settings(
        groq_api_key="gsk_dummy",
        groq_model="llama-3.3-70b-versatile",
        database_path=db_path,
        chroma_dir=chroma_dir,
        data_dir=BASE_DIR / "data",
    )


def test_asking_price_does_not_create_order(order_settings: Settings) -> None:
    """A product or price question must never save an order."""
    agent = PaperNestAgent(order_settings, llm=OrderFlowMockLLM())
    res = agent.chat("What is the price of this notebook?", thread_id="t-price")
    assert res["order"] is None
    assert db.get_orders_for_thread(order_settings.database_path, "t-price") == []


def test_i_want_to_order_is_not_confirmation_and_does_not_save(order_settings: Settings) -> None:
    """'I want to order...' prepares a pending summary but does not save to SQLite."""
    assert is_explicit_confirmation("I want to order three notebooks.") is False
    assert is_explicit_confirmation("Please confirm my order.") is True

    agent = PaperNestAgent(order_settings, llm=OrderFlowMockLLM())
    res = agent.chat("I want to order three notebooks.", thread_id="t-pending")

    assert res["order"] is not None
    assert res["order"]["status"] == "pending_confirmation"
    assert db.get_orders_for_thread(order_settings.database_path, "t-pending") == []


def test_invalid_product_zero_quantity_and_out_of_stock_rejected(order_settings: Settings) -> None:
    """Invalid product, zero/negative quantity, and out-of-stock items are rejected."""
    db_path = order_settings.database_path

    bad_prod = validate_pending_order(db_path, "Nonexistent Pen", 1, "Asha", "9876543210")
    assert bad_prod["valid"] is False

    zero_qty = validate_pending_order(db_path, "Classic Ruled Notebook (A5)", 0, "Asha", "9876543210")
    assert zero_qty["valid"] is False

    neg_qty = validate_pending_order(db_path, "Classic Ruled Notebook (A5)", -2, "Asha", "9876543210")
    assert neg_qty["valid"] is False

    oos = validate_pending_order(db_path, "Pastel Highlighter Set (4 pcs)", 1, "Asha", "9876543210")
    assert oos["valid"] is False

    with pytest.raises(ValueError, match="Insufficient stock"):
        db.create_confirmed_order_atomic(
            db_path,
            thread_id="t-oos",
            product_id=8,
            quantity=1,
            customer_name="Asha",
            customer_contact="9876543210",
        )


def test_confirmed_order_saves_once_and_prevents_duplicates(order_settings: Settings) -> None:
    """Explicit confirmation saves the order once, decrements stock, and blocks duplicate saves."""
    agent = PaperNestAgent(order_settings, llm=OrderFlowMockLLM())
    tid = "t-confirm"

    # Step 1: Prepare pending summary
    prep = agent.chat("I want to order 3 notebooks for Asha, 9876543210.", thread_id=tid)
    assert prep["order"]["status"] == "pending_confirmation"
    assert db.get_orders_for_thread(order_settings.database_path, tid) == []

    # Step 2: Explicitly confirm
    conf = agent.chat("Please confirm my order.", thread_id=tid)
    assert conf["status"] == "ok"
    assert conf["order"]["id"] == 1
    assert conf["order"]["total_price"] == 360.0

    # Stock decremented from 25 -> 22
    stock = db.check_stock(order_settings.database_path, 1)
    assert stock["stock_quantity"] == 22

    # Step 3: Repeating confirmation must NOT create a second order
    agent.chat("Please confirm my order.", thread_id=tid)
    orders = db.get_orders_for_thread(order_settings.database_path, tid)
    assert len(orders) == 1

    # Step 4: Another customer's thread cannot see this order
    assert db.get_orders_for_thread(order_settings.database_path, "other-customer") == []


def test_failed_database_write_is_not_reported_as_success(
    order_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If SQLite fails during confirmation, the agent reports failure and does not claim success."""
    agent = PaperNestAgent(order_settings, llm=OrderFlowMockLLM())
    tid = "t-dbfail"
    agent.chat("I want to order 3 notebooks.", thread_id=tid)

    def broken_save(*args, **kwargs):
        raise RuntimeError("Simulated disk write failure")

    monkeypatch.setattr(db, "create_confirmed_order_atomic", broken_save)

    res = agent.chat("Please confirm my order.", thread_id=tid)
    assert res["status"] == "error"
    assert res["order"] is None
    assert "NOT placed" in res["answer"]
