"""
Pydantic request and response schemas for the PaperNest FastAPI backend.

Validating all incoming and outgoing JSON here ensures empty/oversized messages
are rejected cleanly and secrets are never included in API responses.
"""

from typing import Any
from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Response for GET /api/health."""

    status: str
    agent_ready: bool


class ChatRequest(BaseModel):
    """Request body for POST /api/chat."""

    message: str = Field(..., max_length=1000, description="Customer message (1-1000 chars).")
    thread_id: str = Field(..., max_length=128, description="Unique browser session ID.")

    @field_validator("message")
    @classmethod
    def validate_message_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message must not be empty or whitespace only.")
        return cleaned

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("thread_id must not be empty.")
        return cleaned


class ChatResponse(BaseModel):
    """Response body for POST /api/chat."""

    answer: str
    thread_id: str
    status: str
    order: dict[str, Any] | None = None
