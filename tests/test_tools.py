"""Tests for Module D: validated AI tools and system prompt rules."""

import json
from pathlib import Path
import pytest

from backend.agent.prompts import SYSTEM_PROMPT
from backend.config import BASE_DIR
from backend.database import init_db, seed_products_from_csv
from backend.rag.ingest import ingest_faq
from backend.tools.order_tools import validate_pending_order
from backend.tools.product_tools import build_product_tools
from backend.tools.shop_tools import build_shop_tools

PRODUCTS_CSV = BASE_DIR / "data" / "products.csv"
FAQ_CSV = BASE_DIR / "data" / "shop_faq.csv"


@pytest.fixture()
def env_data(tmp_path: Path) -> tuple[Path, Path]:
    """Set up isolated SQLite DB and ChromaDB for tool tests."""
    db_path = tmp_path / "tools_test.db"
    chroma_dir = tmp_path / "chroma_tools_test"
    init_db(db_path)
    seed_products_from_csv(db_path, PRODUCTS_CSV)
    ingest_faq(FAQ_CSV, chroma_dir)
    return db_path, chroma_dir


def test_product_tools_return_verified_db_data(env_data: tuple[Path, Path]) -> None:
    """Product tools return real DB rows and clearly mark unknown items as not found."""
    db_path, _ = env_data
    tools = {t.name: t for t in build_product_tools(db_path)}

    listed = json.loads(tools["list_products"].invoke({}))
    assert listed["found"] is True
    assert listed["count"] == 8

    found_pen = json.loads(tools["search_products"].invoke({"query": "blue"}))
    assert found_pen["found"] is True
    assert found_pen["products"][0]["name"] == "Smooth Gel Pen - Blue (0.5mm)"

    missing = json.loads(tools["search_products"].invoke({"query": "gold diamond pen"}))
    assert missing["found"] is False

    price = json.loads(tools["get_product_price"].invoke({"product_id_or_name": "Classic Ruled Notebook (A5)"}))
    assert price["found"] is True
    assert price["price"] == 120.0
    assert price["is_demo"] is True

    stock = json.loads(tools["check_stock"].invoke({"product_id_or_name": "Pastel Highlighter Set (4 pcs)"}))
    assert stock["found"] is True
    assert stock["in_stock"] is False
    assert stock["stock_quantity"] == 0


def test_shop_faq_tool_retrieves_and_handles_missing(env_data: tuple[Path, Path]) -> None:
    """FAQ tool returns relevant passages and reports when no verified info exists."""
    _, chroma_dir = env_data
    tools = {t.name: t for t in build_shop_tools(chroma_dir)}

    hours = json.loads(tools["search_shop_faq"].invoke({"question": "What are your opening hours?"}))
    assert hours["found"] is True
    assert len(hours["results"]) >= 1

    unknown = json.loads(tools["search_shop_faq"].invoke({"question": "Who won the 1998 football world cup?"}))
    assert unknown["found"] is False


def test_validate_pending_order_checks_stock_and_never_saves(env_data: tuple[Path, Path]) -> None:
    """Order validation rejects bad inputs/stock and returns pending summary without saving."""
    db_path, _ = env_data

    bad_qty = validate_pending_order(db_path, "Classic Ruled Notebook (A5)", 0, "Asha", "9999999999")
    assert bad_qty["valid"] is False

    out_of_stock = validate_pending_order(db_path, "Pastel Highlighter Set (4 pcs)", 1, "Asha", "9999999999")
    assert out_of_stock["valid"] is False
    assert "Insufficient stock" in out_of_stock["error"]

    valid = validate_pending_order(db_path, "Classic Ruled Notebook (A5)", 3, "Asha", "9999999999")
    assert valid["valid"] is True
    assert valid["saved"] is False
    assert valid["summary"]["total_price"] == 360.0


def test_system_prompt_contains_core_safety_rules() -> None:
    """System prompt instructs the agent not to invent facts or fake order confirmation."""
    assert "PaperNest" in SYSTEM_PROMPT
    assert "NEVER guess or invent" in SYSTEM_PROMPT
    assert "demonstration data" in SYSTEM_PROMPT
    assert "NEVER claim an order has been placed" in SYSTEM_PROMPT
