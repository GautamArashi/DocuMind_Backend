from pathlib import Path
from typing import Any

import chromadb

from app.config import settings
from app.ingest import Chunk

COLLECTION_NAME = "chunks"
INSERT_BATCH_SIZE = 500

_client: chromadb.ClientAPI | None = None
_client_path: Path | None = None


def _get_collection():
    global _client, _client_path
    chroma_path = settings.data_dir / "chroma"
    if _client is None or _client_path != chroma_path:
        chroma_path.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(chroma_path))
        _client_path = chroma_path
    return _client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(
    user_id: str,
    doc_id: str,
    doc_name: str,
    chunks: list[Chunk],
    labels: list[str],
    vectors: list[list[float]],
) -> None:
    """Insert chunks and embeddings into ChromaDB in batches of 500."""
    if not chunks:
        return

    collection = _get_collection()
    for start in range(0, len(chunks), INSERT_BATCH_SIZE):
        end = start + INSERT_BATCH_SIZE
        batch_chunks = chunks[start:end]
        batch_vectors = vectors[start:end]

        ids = [f"{user_id}:{doc_id}:{c.index}" for c in batch_chunks]
        documents = [c.text for c in batch_chunks]
        metadatas = [
            {
                "user_id": user_id,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "unit": c.unit,
                "label": labels[c.unit - 1],
                "idx": c.index,
            }
            for c in batch_chunks
        ]
        collection.add(
            ids=ids,
            embeddings=batch_vectors,
            documents=documents,
            metadatas=metadatas,
        )


def search(
    user_id: str,
    doc_ids: list[str],
    vector: list[float],
    k: int,
) -> list[dict[str, Any]]:
    """Search chunks scoped to user_id and doc_ids."""
    if not doc_ids or k <= 0:
        return []

    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []

    doc_filter: dict[str, Any] = (
        {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
    )
    where = {"$and": [{"user_id": user_id}, doc_filter]}

    results = collection.query(
        query_embeddings=[vector],
        n_results=min(k, total),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    return [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(docs, metas, dists)
    ]


def delete_doc(user_id: str, doc_id: str) -> None:
    """Delete all chunks belonging to a user's document."""
    collection = _get_collection()
    collection.delete(where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]})
