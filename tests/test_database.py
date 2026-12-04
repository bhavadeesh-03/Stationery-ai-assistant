"""Tests for Module B: SQLite database, demo product seeding, and lookups."""

from pathlib import Path
import sqlite3
import pytest

from backend.config import BASE_DIR
from backend.database import (
    check_stock,
    get_product_price,
    init_db,
    list_active_products,
    owner_update_stock,
    search_products,
    seed_products_from_csv,
)

DEMO_CSV = BASE_DIR / "data" / "products.csv"


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Path:
    """Create a fresh temporary SQLite database seeded with demo products."""
    db_path = tmp_path / "test_papernest.db"
    init_db(db_path)
    seed_products_from_csv(db_path, DEMO_CSV)
    return db_path


def test_seed_products_is_idempotent_and_labelled_demo(seeded_db: Path) -> None:
    """Seeding twice does not duplicate rows, and all sample items are marked demo."""
    inserted_second_time = seed_products_from_csv(seeded_db, DEMO_CSV)
    assert inserted_second_time == 0

    products = list_active_products(seeded_db)
    assert len(products) == 8  # 9 rows in CSV, 1 is inactive
    assert all(p.is_demo is True for p in products)


def test_list_active_products_excludes_inactive(seeded_db: Path) -> None:
    """Inactive products must not appear in public product listings."""
    products = list_active_products(seeded_db)
    names = [p.name for p in products]
    assert "Archived Vintage Fountain Pen" not in names


def test_search_products_finds_by_name_and_category(seeded_db: Path) -> None:
    """Searching by 'blue' or 'Notebooks' returns matching active products."""
    blue_matches = search_products(seeded_db, "blue")
    assert len(blue_matches) == 1
    assert blue_matches[0].name == "Smooth Gel Pen - Blue (0.5mm)"

    notebook_matches = search_products(seeded_db, "Notebooks")
    assert len(notebook_matches) == 2


def test_search_unknown_product_returns_empty_and_handles_sql_injection(seeded_db: Path) -> None:
    """Unknown queries return empty lists, and SQL-like strings do not break queries."""
    assert search_products(seeded_db, "diamond fountain pen") == []
    assert search_products(seeded_db, "'; DROP TABLE products; --") == []

    # Table must still exist and be intact
    assert len(list_active_products(seeded_db)) == 8


def test_get_product_price_and_check_stock(seeded_db: Path) -> None:
    """Price and stock lookups return exact DB values and handle out-of-stock items."""
    price_info = get_product_price(seeded_db, "Classic Ruled Notebook (A5)")
    assert price_info is not None
    assert price_info["price"] == 120.0
    assert price_info["is_demo"] is True

    stock_info = check_stock(seeded_db, "Pastel Highlighter Set (4 pcs)")
    assert stock_info is not None
    assert stock_info["stock_quantity"] == 0
    assert stock_info["in_stock"] is False

    assert get_product_price(seeded_db, "Nonexistent Item") is None
    assert check_stock(seeded_db, "Nonexistent Item") is None


def test_owner_update_stock_requires_authorization(seeded_db: Path) -> None:
    """Stock cannot be modified without explicit owner authorization."""
    with pytest.raises(PermissionError):
        owner_update_stock(seeded_db, 1, 99, authorized=False)

    with pytest.raises(ValueError):
        owner_update_stock(seeded_db, 1, -5, authorized=True)

    updated = owner_update_stock(seeded_db, 1, 10, authorized=True)
    assert updated.stock_quantity == 10


def test_orders_table_exists(seeded_db: Path) -> None:
    """Verify the orders table was created by init_db."""
    with sqlite3.connect(str(seeded_db)) as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='orders'"
        ).fetchone()
    assert row is not None
