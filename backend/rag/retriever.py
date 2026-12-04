"""
FAQ semantic retriever for PaperNest RAG (ChromaDB).

Given a customer question, this module queries ChromaDB for the most relevant
FAQ passages and filters out weak/irrelevant matches using a distance threshold
so the AI assistant never invents policies when verified info is absent.
"""

from pathlib import Path

from backend.rag.ingest import DEFAULT_COLLECTION_NAME, get_chroma_client

# ChromaDB uses L2 (squared Euclidean) distance by default for MiniLM embeddings.
# Lower distance = closer semantic match. Matches above this threshold are
# treated as not relevant enough to answer reliably.
DEFAULT_MAX_DISTANCE = 1.45


def retrieve_faq(
    query: str,
    chroma_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    *,
    top_k: int = 3,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> list[dict]:
    """
    Retrieve relevant FAQ passages for `query`.

    Returns an empty list if the query is blank, the collection does not exist,
    or no passage meets the relevance threshold (`max_distance`).
    """
    cleaned = query.strip()
    if not cleaned:
        return []

    client = get_chroma_client(chroma_dir)
    existing_names = [c.name for c in client.list_collections()]
    if collection_name not in existing_names:
        return []

    collection = client.get_collection(name=collection_name)
    total_docs = collection.count()
    if total_docs == 0:
        return []

    results = collection.query(
        query_texts=[cleaned],
        n_results=min(top_k, total_docs),
        include=["documents", "metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches: list[dict] = []
    for doc_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
        if dist <= max_distance:
            matches.append(
                {
                    "id": doc_id,
                    "category": meta.get("category", ""),
                    "question": meta.get("question", ""),
                    "answer": meta.get("answer", ""),
                    "is_demo": bool(meta.get("is_demo", True)),
                    "distance": round(float(dist), 4),
                    "document": doc_text,
                }
            )
    return matches
