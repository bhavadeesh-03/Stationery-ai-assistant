"""
FAQ ingestion pipeline for PaperNest RAG (ChromaDB).

This module reads `data/shop_faq.csv`, optionally splits long entries,
generates embeddings via ChromaDB's configured embedding function, and
upserts them into a persistent ChromaDB collection without duplicating
documents on repeated runs.

To rebuild the vector collection after editing `data/shop_faq.csv`, run:
    python -m backend.rag.ingest --rebuild
"""

import argparse
import csv
from pathlib import Path
import chromadb

from backend.config import load_settings

DEFAULT_COLLECTION_NAME = "papernest_faq"


def _split_long_text(text: str, max_chars: int = 500) -> list[str]:
    """Split text into chunks only when it exceeds `max_chars`."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        chunks.append(cleaned[start:end].strip())
        start = end
    return [c for c in chunks if c]


def load_faq_documents(csv_path: Path) -> list[dict]:
    """Load FAQ entries from CSV and prepare document chunks for ChromaDB."""
    if not csv_path.exists():
        raise FileNotFoundError(f"FAQ CSV not found: {csv_path}")

    docs: list[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            faq_id = row["id"].strip()
            category = row["category"].strip()
            question = row["question"].strip()
            answer = row["answer"].strip()
            is_demo = bool(int(row.get("is_demo", 1)))

            full_text = f"Category: {category}\nQuestion: {question}\nAnswer: {answer}"
            chunks = _split_long_text(full_text)
            for idx, chunk in enumerate(chunks):
                doc_id = f"faq-{faq_id}" if len(chunks) == 1 else f"faq-{faq_id}-chunk-{idx}"
                docs.append(
                    {
                        "id": doc_id,
                        "document": chunk,
                        "metadata": {
                            "faq_id": faq_id,
                            "category": category,
                            "question": question,
                            "answer": answer,
                            "is_demo": is_demo,
                        },
                    }
                )
    return docs


def get_chroma_client(chroma_dir: Path) -> chromadb.PersistentClient:
    """Create or open a persistent local ChromaDB client."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def ingest_faq(
    csv_path: Path,
    chroma_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    *,
    rebuild: bool = False,
) -> int:
    """
    Ingest FAQ documents into ChromaDB.

    Uses `upsert` with deterministic IDs so repeated runs update existing
    entries instead of creating duplicates. Pass `rebuild=True` to delete
    and recreate the collection from scratch.
    """
    docs = load_faq_documents(csv_path)
    client = get_chroma_client(chroma_dir)

    if rebuild:
        existing_names = [c.name for c in client.list_collections()]
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(name=collection_name)
    if not docs:
        return 0

    collection.upsert(
        ids=[d["id"] for d in docs],
        documents=[d["document"] for d in docs],
        metadatas=[d["metadata"] for d in docs],
    )
    return len(docs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PaperNest FAQ CSV into ChromaDB.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the ChromaDB FAQ collection from scratch.",
    )
    args = parser.parse_args()

    settings = load_settings(require_api_key=False)
    csv_path = settings.data_dir / "shop_faq.csv"
    count = ingest_faq(csv_path, settings.chroma_dir, rebuild=args.rebuild)
    print(f"Ingested {count} FAQ document(s) into {settings.chroma_dir}")


if __name__ == "__main__":
    main()
