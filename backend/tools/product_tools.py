"""
Validated product catalogue tools for the PaperNest AI assistant.

These tools wrap `backend/database.py` functions with strict input validation
and return structured JSON strings so the LLM can read verified database
results without ever touching SQL directly.
"""

import json
from pathlib import Path
from langchain_core.tools import tool

from backend import database as db


def build_product_tools(db_path: Path) -> list:
    """Create LangChain tools bound to a specific SQLite database path."""

    @tool
    def list_products() -> str:
        """List all active stationery products currently in the PaperNest catalogue."""
        products = db.list_active_products(db_path)
        if not products:
            return json.dumps({"found": False, "message": "No active products found in the catalogue."})
        return json.dumps(
            {
                "found": True,
                "count": len(products),
                "products": [p.model_dump() for p in products],
            }
        )

    @tool
    def search_products(query: str) -> str:
        """Search active stationery products by name, category, or keyword (e.g. 'blue pen', 'notebook')."""
        cleaned = (query or "").strip()
        if not cleaned:
            return json.dumps({"found": False, "error": "Please provide a non-empty search term."})
        matches = db.search_products(db_path, cleaned)
        if not matches:
            return json.dumps(
                {
                    "found": False,
                    "query": cleaned,
                    "message": "No matching products found in the catalogue. Please confirm availability with the shop owner.",
                }
            )
        return json.dumps(
            {
                "found": True,
                "count": len(matches),
                "products": [p.model_dump() for p in matches],
            }
        )

    @tool
    def get_product_price(product_id_or_name: str) -> str:
        """Get the current price of a specific stationery product by its ID or name."""
        cleaned = (product_id_or_name or "").strip()
        if not cleaned:
            return json.dumps({"found": False, "error": "Please provide a product ID or name."})
        result = db.get_product_price(db_path, cleaned)
        if result is None:
            return json.dumps(
                {
                    "found": False,
                    "query": cleaned,
                    "message": "Product not found in the catalogue. Please confirm with the shop owner.",
                }
            )
        return json.dumps({"found": True, **result})

    @tool
    def check_stock(product_id_or_name: str) -> str:
        """Check the available stock quantity for a specific stationery product by its ID or name."""
        cleaned = (product_id_or_name or "").strip()
        if not cleaned:
            return json.dumps({"found": False, "error": "Please provide a product ID or name."})
        result = db.check_stock(db_path, cleaned)
        if result is None:
            return json.dumps(
                {
                    "found": False,
                    "query": cleaned,
                    "message": "Product not found in the catalogue. Please confirm stock with the shop owner.",
                }
            )
        return json.dumps({"found": True, **result})

    return [list_products, search_products, get_product_price, check_stock]
