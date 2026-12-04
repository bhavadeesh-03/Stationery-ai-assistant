"""
SQLite database layer for PaperNest Stationery Shop.

This module owns:
- Creating the `products` and `orders` tables.
- Loading clearly labelled demonstration products from `data/products.csv`.
- Providing safe, parameterized read/search functions for products, prices, and stock.
- Providing an owner-only stock update function (never exposed publicly).
"""

import csv
import sqlite3
from pathlib import Path

from backend.models import OrderRecord, ProductRecord


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with Row access and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path) -> None:
    """Create the `products` and `orders` tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                price REAL NOT NULL CHECK (price >= 0),
                stock_quantity INTEGER NOT NULL CHECK (stock_quantity >= 0),
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
                is_demo INTEGER NOT NULL DEFAULT 1 CHECK (is_demo IN (0, 1))
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                customer_contact TEXT NOT NULL,
                product_id INTEGER NOT NULL,
                product_name TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                unit_price REAL NOT NULL CHECK (unit_price >= 0),
                total_price REAL NOT NULL CHECK (total_price >= 0),
                status TEXT NOT NULL DEFAULT 'confirmed',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (product_id) REFERENCES products(id)
            );
            """
        )
        conn.commit()


def seed_products_from_csv(
    db_path: Path,
    csv_path: Path,
    *,
    replace: bool = False,
) -> int:
    """
    Load products from a CSV file into SQLite.

    By default (`replace=False`), this only inserts rows if the `products` table
    is empty so restarts do not duplicate data. Shop owners can pass `replace=True`
    when updating `data/products.csv` with real inventory.
    """
    init_db(db_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Products CSV not found: {csv_path}")

    with get_connection(db_path) as conn:
        existing_count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        if existing_count > 0 and not replace:
            return 0

        if replace:
            conn.execute("DELETE FROM products")

        inserted = 0
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                conn.execute(
                    """
                    INSERT INTO products (
                        id, name, category, description, price, stock_quantity, is_active, is_demo
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(row["id"]),
                        row["name"].strip(),
                        row["category"].strip(),
                        row["description"].strip(),
                        float(row["price"]),
                        int(row["stock_quantity"]),
                        int(row.get("is_active", 1)),
                        int(row.get("is_demo", 1)),
                    ),
                )
                inserted += 1
        conn.commit()
        return inserted


def _row_to_product(row: sqlite3.Row) -> ProductRecord:
    """Convert a SQLite row into a typed ProductRecord."""
    return ProductRecord(
        id=row["id"],
        name=row["name"],
        category=row["category"],
        description=row["description"],
        price=row["price"],
        stock_quantity=row["stock_quantity"],
        is_active=bool(row["is_active"]),
        is_demo=bool(row["is_demo"]),
    )


def list_active_products(
    db_path: Path,
    *,
    include_out_of_stock: bool = True,
) -> list[ProductRecord]:
    """Return all active products ordered by ID."""
    query = "SELECT * FROM products WHERE is_active = 1"
    if not include_out_of_stock:
        query += " AND stock_quantity > 0"
    query += " ORDER BY id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [_row_to_product(row) for row in rows]


def search_products(db_path: Path, query: str) -> list[ProductRecord]:
    """
    Search active products by name, category, or description using a
    parameterized LIKE query (with token-AND fallback when punctuation differs).
    """
    cleaned = query.strip()
    if not cleaned:
        return list_active_products(db_path)

    pattern = f"%{cleaned}%"
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM products
            WHERE is_active = 1
              AND (name LIKE ? OR category LIKE ? OR description LIKE ?)
            ORDER BY id ASC
            """,
            (pattern, pattern, pattern),
        ).fetchall()

        if not rows:
            tokens = [tok.strip("()[]{.,!?") for tok in cleaned.split()]
            tokens = [tok for tok in tokens if tok]
            if tokens:
                clauses = " AND ".join(
                    "(name LIKE ? OR category LIKE ? OR description LIKE ?)" for _ in tokens
                )
                params: list[str] = []
                for tok in tokens:
                    tok_pat = f"%{tok}%"
                    params.extend([tok_pat, tok_pat, tok_pat])
                rows = conn.execute(
                    f"SELECT * FROM products WHERE is_active = 1 AND {clauses} ORDER BY id ASC",
                    params,
                ).fetchall()
    return [_row_to_product(row) for row in rows]


def get_product_by_id_or_name(
    db_path: Path,
    identifier: int | str,
) -> ProductRecord | None:
    """
    Look up a single active product by numeric ID, exact name, or partial name.
    Returns None if no active product matches.
    """
    with get_connection(db_path) as conn:
        # 1. Try numeric ID if identifier is an int or digit string
        if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.strip().isdigit()):
            product_id = int(identifier)
            row = conn.execute(
                "SELECT * FROM products WHERE id = ? AND is_active = 1",
                (product_id,),
            ).fetchone()
            if row is not None:
                return _row_to_product(row)

        name_query = str(identifier).strip()
        if not name_query:
            return None

        # 2. Try case-insensitive exact match
        row = conn.execute(
            "SELECT * FROM products WHERE LOWER(name) = LOWER(?) AND is_active = 1",
            (name_query,),
        ).fetchone()
        if row is not None:
            return _row_to_product(row)

        # 3. Fallback to partial match (first matching active product)
        row = conn.execute(
            "SELECT * FROM products WHERE name LIKE ? AND is_active = 1 ORDER BY id ASC LIMIT 1",
            (f"%{name_query}%",),
        ).fetchone()
        if row is not None:
            return _row_to_product(row)

    # 4. Token-based fallback (e.g. "Classic Ruled Notebook A5" -> "Classic Ruled Notebook (A5)")
    matches = search_products(db_path, name_query)
    return matches[0] if matches else None


def get_product_price(db_path: Path, identifier: int | str) -> dict | None:
    """Return verified price details for an active product, or None if not found."""
    product = get_product_by_id_or_name(db_path, identifier)
    if product is None:
        return None
    return {
        "product_id": product.id,
        "name": product.name,
        "price": product.price,
        "is_demo": product.is_demo,
    }


def check_stock(db_path: Path, identifier: int | str) -> dict | None:
    """Return verified stock details for an active product, or None if not found."""
    product = get_product_by_id_or_name(db_path, identifier)
    if product is None:
        return None
    return {
        "product_id": product.id,
        "name": product.name,
        "stock_quantity": product.stock_quantity,
        "in_stock": product.stock_quantity > 0,
        "is_demo": product.is_demo,
    }


def owner_update_stock(
    db_path: Path,
    product_id: int,
    new_quantity: int,
    *,
    authorized: bool = False,
) -> ProductRecord:
    """
    Update a product's stock quantity (owner-only internal function).

    Public API routes and the AI agent must never call this with `authorized=True`.
    """
    if not authorized:
        raise PermissionError("Inventory updates require shop-owner authorization.")
    if new_quantity < 0:
        raise ValueError("Stock quantity cannot be negative.")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE products SET stock_quantity = ? WHERE id = ?",
            (new_quantity, product_id),
        )
        if cursor.rowcount == 0:
            raise LookupError(f"Product ID {product_id} not found.")
        conn.commit()
        row = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
    return _row_to_product(row)


def _row_to_order(row: sqlite3.Row) -> OrderRecord:
    """Convert a SQLite row into a typed OrderRecord."""
    return OrderRecord(
        id=row["id"],
        thread_id=row["thread_id"],
        customer_name=row["customer_name"],
        customer_contact=row["customer_contact"],
        product_id=row["product_id"],
        product_name=row["product_name"],
        quantity=row["quantity"],
        unit_price=row["unit_price"],
        total_price=row["total_price"],
        status=row["status"],
        created_at=row["created_at"],
    )


def create_confirmed_order_atomic(
    db_path: Path,
    *,
    thread_id: str,
    product_id: int,
    quantity: int,
    customer_name: str,
    customer_contact: str,
) -> OrderRecord:
    """
    Revalidate stock, decrement inventory, and save a confirmed order inside
    a single SQLite transaction. Raises ValueError if validation/stock fails.
    """
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
        raise ValueError("Quantity must be a positive whole number.")

    name_clean = (customer_name or "").strip()
    contact_clean = (customer_contact or "").strip()
    thread_clean = (thread_id or "").strip()
    if not name_clean or not contact_clean or not thread_clean:
        raise ValueError("Customer name, contact details, and session ID are required.")

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        product_row = conn.execute(
            "SELECT * FROM products WHERE id = ? AND is_active = 1",
            (product_id,),
        ).fetchone()
        if product_row is None:
            raise ValueError("Selected product is no longer available.")

        available = int(product_row["stock_quantity"])
        if available < quantity:
            raise ValueError(
                f"Insufficient stock for '{product_row['name']}'. "
                f"Requested: {quantity}, Available: {available}."
            )

        unit_price = float(product_row["price"])
        total_price = round(unit_price * quantity, 2)

        upd = conn.execute(
            """
            UPDATE products
            SET stock_quantity = stock_quantity - ?
            WHERE id = ? AND stock_quantity >= ?
            """,
            (quantity, product_id, quantity),
        )
        if upd.rowcount != 1:
            raise ValueError("Stock changed before confirmation; could not reserve items.")

        cur = conn.execute(
            """
            INSERT INTO orders (
                thread_id, customer_name, customer_contact,
                product_id, product_name, quantity,
                unit_price, total_price, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'confirmed')
            """,
            (
                thread_clean,
                name_clean,
                contact_clean,
                product_id,
                product_row["name"],
                quantity,
                unit_price,
                total_price,
            ),
        )
        order_id = cur.lastrowid
        order_row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        conn.commit()
        return _row_to_order(order_row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_orders_for_thread(db_path: Path, thread_id: str) -> list[OrderRecord]:
    """Return confirmed orders belonging ONLY to the given `thread_id`."""
    cleaned = (thread_id or "").strip()
    if not cleaned:
        return []
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM orders WHERE thread_id = ? ORDER BY id DESC",
            (cleaned,),
        ).fetchall()
    return [_row_to_order(r) for r in rows]
