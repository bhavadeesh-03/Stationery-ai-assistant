"""
Validated FAQ retrieval tool for the PaperNest AI assistant.

Wraps ChromaDB RAG retrieval (`backend/rag/retriever.py`) so the assistant
can look up verified shop policies without inventing answers.
"""

import json
from pathlib import Path
from langchain_core.tools import tool

from backend.rag.retriever import retrieve_faq


def build_shop_tools(chroma_dir: Path) -> list:
    """Create LangChain FAQ tools bound to a specific ChromaDB directory."""

    @tool
    def search_shop_faq(question: str) -> str:
        """Search PaperNest's FAQ and policy knowledge base for shop hours, delivery, returns, payments, or ordering rules."""
        cleaned = (question or "").strip()
        if not cleaned:
            return json.dumps({"found": False, "error": "Please provide a non-empty question."})

        hits = retrieve_faq(cleaned, chroma_dir)
        if not hits:
            return json.dumps(
                {
                    "found": False,
                    "message": "No verified FAQ information found for this question. Please recommend checking with the shop owner.",
                }
            )
        return json.dumps({"found": True, "results": hits})

    return [search_shop_faq]
