"""Persistent Chroma, one collection per chunking strategy: docs_A and docs_B.

Collections use cosine distance (distance = 1 - cosine similarity). Each collection
remembers which embedding model built it, so we never mix incompatible vectors.
"""
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings


def get_client() -> "chromadb.ClientAPI":
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


def collection_name(strategy: str) -> str:
    return f"docs_{strategy.upper()}"


def reset_collection(strategy: str):
    """Drop and recreate -> rebuilding is always idempotent (no stale or duplicate chunks)."""
    client = get_client()
    try:
        client.delete_collection(collection_name(strategy))
    except Exception:
        pass  # did not exist yet
    return client.create_collection(
        name=collection_name(strategy),
        metadata={"hnsw:space": "cosine", "embedding_id": settings.embedding_id},
    )


def get_collection(strategy: str):
    col = get_client().get_collection(collection_name(strategy))
    built_with = (col.metadata or {}).get("embedding_id")
    if built_with and built_with != settings.embedding_id:
        raise RuntimeError(
            f"Index {col.name} was built with {built_with} but .env uses {settings.embedding_id}. "
            f"Rebuild: python scripts/build_index.py --strategy {strategy.upper()}"
        )
    return col


def add_chunks(collection, chunks: list[dict], vectors: list[list[float]], batch: int = 256) -> None:
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=vectors[i:i + batch],
            documents=[c["text"] for c in part],
            metadatas=[{k: v for k, v in c.items() if k != "text"} for c in part],
        )
