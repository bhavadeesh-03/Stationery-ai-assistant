"""
Data models for PaperNest products and customer orders.

Using Pydantic models gives us clear types and automatic validation when data
moves between SQLite, the AI tools, and the FastAPI endpoints.
"""

from pydantic import BaseModel, Field


class ProductRecord(BaseModel):
    """Represents a single stationery item in the PaperNest SQLite catalogue."""

    id: int
    name: str
    category: str
    description: str
    price: float = Field(ge=0)
    stock_quantity: int = Field(ge=0)
    is_active: bool = True
    is_demo: bool = True


class OrderRecord(BaseModel):
    """Represents a confirmed customer order stored in SQLite."""

    id: int
    thread_id: str
    customer_name: str
    customer_contact: str
    product_id: int
    product_name: str
    quantity: int = Field(gt=0)
    unit_price: float = Field(ge=0)
    total_price: float = Field(ge=0)
    status: str
    created_at: str
