"""
Order preparation tool for the PaperNest AI assistant.

Validates product existence, positive integer quantity, stock availability,
and computes the total price from SQLite. Does NOT save the order to the
database — saving happens only after explicit customer confirmation in the
deterministic backend order workflow (Module F).
"""

import json
import re
from pathlib import Path
from typing import Any
from langchain_core.tools import tool

from backend import database as db

_CONFIRM_PATTERNS = (
    re.compile(r"^(yes[,\s]+)?(please\s+)?confirm(\s+my)?(\s+order)?[.!]*$"),
    re.compile(r"^i\s+confirm(\s+my)?(\s+order)?[.!]*$"),
    re.compile(r"^(yes[,\s]+)?(please\s+)?place(\s+the|\s+my)?\s+order[.!]*$"),
)
_CANCEL_PATTERNS = (
    re.compile(r"^(no[,\s]+)?(please\s+)?cancel(\s+my)?(\s+order)?[.!]*$"),
    re.compile(r"^never\s*mind[.!]*$"),
)


def is_explicit_confirmation(message: str) -> bool:
    """
    Return True ONLY when the customer explicitly confirms a pending order summary.
    Questions, 'I want to order...', and negations always return False.
    """
    cleaned = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not cleaned or "?" in cleaned:
        return False
    if any(neg in cleaned for neg in ("don't", "do not", "not ", "cancel", "no ")):
        return False
    return any(pat.match(cleaned) for pat in _CONFIRM_PATTERNS)


def is_order_cancellation(message: str) -> bool:
    """Return True when the customer asks to cancel a pending order summary."""
    cleaned = re.sub(r"\s+", " ", (message or "").strip().lower())
    return any(pat.match(cleaned) for pat in _CANCEL_PATTERNS)


class PendingOrderStore:
    """In-memory store of unconfirmed order summaries keyed by `thread_id`."""

    def __init__(self) -> None:
        self._pending: dict[str, dict[str, Any]] = {}

    def get(self, thread_id: str) -> dict[str, Any] | None:
        return self._pending.get(thread_id)

    def set(self, thread_id: str, summary: dict[str, Any]) -> None:
        self._pending[thread_id] = summary

    def clear(self, thread_id: str) -> None:
        self._pending.pop(thread_id, None)


def validate_pending_order(
    db_path: Path,
    product_id_or_name: str,
    quantity: int,
    customer_name: str,
    customer_contact: str,
) -> dict:
    """
    Validate an order request against SQLite and return a structured summary dict.
    Never writes to the `orders` table.
    """
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
        return {"valid": False, "error": "Quantity must be a positive whole number (at least 1)."}

    name_clean = (customer_name or "").strip()
    contact_clean = (customer_contact or "").strip()
    if not name_clean or not contact_clean:
        return {
            "valid": False,
            "error": "Customer name and contact details are required before preparing an order summary.",
        }

    product = db.get_product_by_id_or_name(db_path, product_id_or_name)
    if product is None:
        return {
            "valid": False,
            "error": f"Product '{product_id_or_name}' was not found in the active catalogue.",
        }

    if product.stock_quantity < quantity:
        return {
            "valid": False,
            "error": (
                f"Insufficient stock for '{product.name}'. "
                f"Requested: {quantity}, Available: {product.stock_quantity}."
            ),
        }

    total_price = round(product.price * quantity, 2)
    return {
        "valid": True,
        "status": "pending_confirmation",
        "saved": False,
        "summary": {
            "product_id": product.id,
            "product_name": product.name,
            "quantity": quantity,
            "unit_price": product.price,
            "total_price": total_price,
            "customer_name": name_clean,
            "customer_contact": contact_clean,
            "is_demo": product.is_demo,
        },
        "message": "Order summary prepared. Ask the customer to explicitly confirm these exact details before saving.",
    }


def build_order_tools(db_path: Path) -> list:
    """Create LangChain order-preparation tools bound to a SQLite database path."""

    @tool
    def prepare_order_summary(
        product_id_or_name: str,
        quantity: int,
        customer_name: str,
        customer_contact: str,
    ) -> str:
        """
        Validate a customer's order details against the database and return a
        pending order summary. Does NOT place or save the order yet.
        """
        result = validate_pending_order(
            db_path=db_path,
            product_id_or_name=product_id_or_name,
            quantity=quantity,
            customer_name=customer_name,
            customer_contact=customer_contact,
        )
        return json.dumps(result)

    return [prepare_order_summary]
