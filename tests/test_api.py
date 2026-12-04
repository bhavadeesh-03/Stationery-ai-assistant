"""Tests for Module G: FastAPI endpoints, validation, and secret safety."""

from pathlib import Path
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import pytest

from backend.config import BASE_DIR, Settings
from backend.main import create_app


class MockApiLLM:
    """Lightweight mock LLM for FastAPI endpoint tests."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        last = messages[-1]
        if last.type == "tool":
            return AIMessage(content=f"Verified info: {last.content}")
        if "blue pen" in str(last.content).lower():
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_api_1",
                        "name": "search_products",
                        "args": {"query": "blue"},
                    }
                ],
            )
        return AIMessage(content="Hello from PaperNest API!")


@pytest.fixture()
def api_client(tmp_path: Path):
    """Create a FastAPI TestClient backed by isolated temp DB and ChromaDB."""
    settings = Settings(
        groq_api_key="gsk_super_secret_test_key_123",
        groq_model="llama-3.3-70b-versatile",
        database_path=tmp_path / "api_test.db",
        chroma_dir=tmp_path / "chroma_api_test",
        data_dir=BASE_DIR / "data",
    )
    app = create_app(settings=settings, llm=MockApiLLM())
    with TestClient(app) as client:
        yield client


def test_health_endpoint_works_and_never_leaks_secrets(api_client: TestClient) -> None:
    """GET /api/health returns ok + agent_ready=True and exposes no API key."""
    res = api_client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "agent_ready": True}
    assert "gsk_super_secret_test_key_123" not in res.text


def test_chat_rejects_empty_and_oversized_messages(api_client: TestClient) -> None:
    """Empty, whitespace, and >1000 char messages are rejected with 422."""
    empty_res = api_client.post("/api/chat", json={"message": "   ", "thread_id": "s1"})
    assert empty_res.status_code == 422

    too_long = "a" * 1001
    long_res = api_client.post("/api/chat", json={"message": too_long, "thread_id": "s1"})
    assert long_res.status_code == 422

    bad_thread = api_client.post("/api/chat", json={"message": "hello", "thread_id": "  "})
    assert bad_thread.status_code == 422


def test_chat_returns_agent_response_and_never_leaks_secrets(api_client: TestClient) -> None:
    """POST /api/chat returns structured ChatResponse with verified DB data."""
    res = api_client.post(
        "/api/chat",
        json={"message": "Do you have blue pens?", "thread_id": "session-xyz"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["thread_id"] == "session-xyz"
    assert "Smooth Gel Pen - Blue (0.5mm)" in body["answer"]
    assert "gsk_super_secret_test_key_123" not in res.text


def test_products_endpoint_returns_demo_catalogue(api_client: TestClient) -> None:
    """GET /api/products returns the 8 active demo products from SQLite."""
    res = api_client.get("/api/products")
    assert res.status_code == 200
    items = res.json()
    assert len(items) == 8
    assert all(item["is_demo"] is True for item in items)


def test_orders_endpoint_requires_thread_id_and_isolates_sessions(api_client: TestClient) -> None:
    """GET /api/orders requires thread_id and never exposes other customers' orders."""
    missing = api_client.get("/api/orders")
    assert missing.status_code == 422

    empty = api_client.get("/api/orders", params={"thread_id": "session-xyz"})
    assert empty.status_code == 200
    assert empty.json() == []


def test_frontend_static_routes_are_served(api_client: TestClient) -> None:
    """GET /, /css/style.css, and /js/app.js serve the frontend website."""
    home = api_client.get("/")
    assert home.status_code == 200
    assert "PaperNest" in home.text

    css = api_client.get("/css/style.css")
    assert css.status_code == 200

    js = api_client.get("/js/app.js")
    assert js.status_code == 200
    assert "textContent" in js.text
