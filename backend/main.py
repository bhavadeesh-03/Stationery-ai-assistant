"""
FastAPI backend for the PaperNest Stationery Shop AI Customer Support Agent.

Start locally with:
    uvicorn backend.main:app --reload
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import database as db
from backend.agent.graph import PaperNestAgent
from backend.config import BASE_DIR, Settings, load_settings
from backend.models import OrderRecord, ProductRecord
from backend.rag.ingest import ingest_faq
from backend.schemas import ChatRequest, ChatResponse, HealthResponse

logger = logging.getLogger(__name__)

ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
]


def create_app(
    *,
    settings: Settings | None = None,
    llm: Any = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        active_settings = settings or load_settings(require_api_key=True)
        db.init_db(active_settings.database_path)
        db.seed_products_from_csv(
            active_settings.database_path,
            active_settings.data_dir / "products.csv",
        )
        ingest_faq(
            active_settings.data_dir / "shop_faq.csv",
            active_settings.chroma_dir,
        )
        application.state.settings = active_settings
        application.state.agent = PaperNestAgent(active_settings, llm=llm)
        logger.info("PaperNest backend initialized (model=%s)", active_settings.groq_model)
        yield

    application = FastAPI(
        title="PaperNest AI Customer Support",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @application.get("/api/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        """Return service status and whether the AI agent is ready (never returns secrets)."""
        agent = getattr(application.state, "agent", None)
        return HealthResponse(status="ok", agent_ready=agent is not None)

    @application.get("/api/products", response_model=list[ProductRecord])
    def list_products() -> list[ProductRecord]:
        """Return active stationery products from SQLite for the website product cards."""
        active_settings: Settings = application.state.settings
        return db.list_active_products(active_settings.database_path)

    @application.get("/api/orders", response_model=list[OrderRecord])
    def list_session_orders(
        thread_id: str = Query(..., min_length=1, max_length=128),
    ) -> list[OrderRecord]:
        """Return confirmed orders belonging ONLY to the caller's `thread_id`."""
        cleaned = thread_id.strip()
        if not cleaned:
            raise HTTPException(status_code=422, detail="thread_id is required.")
        active_settings: Settings = application.state.settings
        return db.get_orders_for_thread(active_settings.database_path, cleaned)

    @application.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest) -> ChatResponse:
        """Send a customer message to the PaperNest AI agent in an isolated session."""
        agent: PaperNestAgent | None = getattr(application.state, "agent", None)
        if agent is None:
            raise HTTPException(status_code=503, detail="AI assistant is not initialized yet.")

        try:
            result = agent.chat(payload.message, payload.thread_id)
            return ChatResponse(
                answer=result["answer"],
                thread_id=result["thread_id"],
                status=result["status"],
                order=result.get("order"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled error in /api/chat")
            raise HTTPException(
                status_code=500,
                detail="An unexpected server error occurred. Please try again.",
            ) from exc

    # Serve the frontend from the same origin when `frontend/index.html` exists
    frontend_dir: Path = BASE_DIR / "frontend"
    css_dir = frontend_dir / "css"
    js_dir = frontend_dir / "js"
    if css_dir.exists():
        application.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
    if js_dir.exists():
        application.mount("/js", StaticFiles(directory=str(js_dir)), name="js")

    @application.get("/", include_in_schema=False)
    def serve_frontend():
        index_file = frontend_dir / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "PaperNest API is running. Frontend will be added in Module H."}

    return application


app = create_app()
