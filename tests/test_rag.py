"""Tests for Module C: FAQ ingestion into ChromaDB and semantic retrieval."""

from pathlib import Path
import pytest

from backend.config import BASE_DIR
from backend.rag.ingest import (
    DEFAULT_COLLECTION_NAME,
    _split_long_text,
    get_chroma_client,
    ingest_faq,
)
from backend.rag.retriever import retrieve_faq

FAQ_CSV = BASE_DIR / "data" / "shop_faq.csv"


@pytest.fixture()
def chroma_dir(tmp_path: Path) -> Path:
    """Create a temporary ChromaDB directory ingested with the demo FAQs."""
    target = tmp_path / "chroma_test"
    ingest_faq(FAQ_CSV, target)
    return target


def test_ingest_is_repeatable_without_duplicates(chroma_dir: Path) -> None:
    """Running ingest_faq twice must upsert rather than duplicate documents."""
    client = get_chroma_client(chroma_dir)
    first_count = client.get_collection(DEFAULT_COLLECTION_NAME).count()
    assert first_count == 7

    ingest_faq(FAQ_CSV, chroma_dir)
    second_count = client.get_collection(DEFAULT_COLLECTION_NAME).count()
    assert second_count == 7


def test_rebuild_replaces_collection(chroma_dir: Path) -> None:
    """Passing rebuild=True recreates the collection cleanly."""
    count = ingest_faq(FAQ_CSV, chroma_dir, rebuild=True)
    assert count == 7
    client = get_chroma_client(chroma_dir)
    assert client.get_collection(DEFAULT_COLLECTION_NAME).count() == 7


def test_split_long_text_only_splits_when_needed() -> None:
    """Short FAQ entries stay as 1 chunk; long text is split into multiple chunks."""
    assert _split_long_text("Short FAQ answer.", max_chars=500) == ["Short FAQ answer."]
    chunks = _split_long_text("A" * 1200, max_chars=500)
    assert len(chunks) == 3
    assert all(len(c) <= 500 for c in chunks)


def test_retrieve_faq_returns_relevant_entries(chroma_dir: Path) -> None:
    """Relevant shop questions return matching FAQ documents."""
    hours_hits = retrieve_faq("What are your opening hours?", chroma_dir)
    assert len(hours_hits) >= 1
    assert hours_hits[0]["category"] == "Hours"
    assert "Monday to Saturday" in hours_hits[0]["answer"]

    delivery_hits = retrieve_faq("Do you deliver to my area?", chroma_dir)
    assert len(delivery_hits) >= 1
    assert delivery_hits[0]["category"] == "Delivery"


def test_retrieve_faq_returns_empty_for_irrelevant_or_blank_queries(
    chroma_dir: Path, tmp_path: Path
) -> None:
    """Out-of-scope, blank, or uninitialized queries return no matches."""
    assert retrieve_faq("Who won the 1998 football world cup?", chroma_dir) == []
    assert retrieve_faq("   ", chroma_dir) == []
    assert retrieve_faq("opening hours", tmp_path / "empty_chroma") == []
