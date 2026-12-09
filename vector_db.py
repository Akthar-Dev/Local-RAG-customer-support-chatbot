
from functools import lru_cache

import chromadb
from langchain_core.documents import Document

import config


METADATA_FIELDS = ("filename", "page", "row", "file_hash")
WRITE_BATCH_SIZE = 500


class VectorDBError(RuntimeError):
    """The vector database could not be opened or used."""


@lru_cache(maxsize=1)
def _get_client() -> chromadb.ClientAPI:
    try:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    except Exception as exc:
        raise VectorDBError(f"Could not open ChromaDB at {config.CHROMA_DIR}: {exc}") from exc


def _get_collection():
    """Open (or create) the collection. Cosine distance suits text embeddings."""
    try:
        return _get_client().get_or_create_collection(
            name=config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"}
        )
    except Exception as exc:
        raise VectorDBError(f"Could not open collection '{config.CHROMA_COLLECTION}': {exc}") from exc


def count() -> int:
    """Number of chunks currently stored."""
    return _get_collection().count()


def get_indexed_files() -> dict[str, str]:
    """Return {filename: file_hash} for every file already in the database."""
    metadatas = _get_collection().get(include=["metadatas"])["metadatas"] or []
    return {m["filename"]: m["file_hash"] for m in metadatas}


def add_chunks(chunks: list[Document], vectors: list[list[float]]) -> None:
    """Store chunks with their embeddings. Ids are stable, so re-adding never duplicates."""
    collection = _get_collection()
    ids, documents, metadatas = [], [], []
    position: dict[str, int] = {} 
    for chunk in chunks:
        meta = {k: chunk.metadata[k] for k in METADATA_FIELDS if k in chunk.metadata}
        n = position.get(meta["filename"], 0)
        position[meta["filename"]] = n + 1
        ids.append(f"{meta['filename']}:{meta['file_hash'][:12]}:{n}")
        documents.append(chunk.page_content)
        metadatas.append(meta)

    try:
        for s in range(0, len(ids), WRITE_BATCH_SIZE):
            e = s + WRITE_BATCH_SIZE
            collection.upsert(
                ids=ids[s:e], documents=documents[s:e],
                metadatas=metadatas[s:e], embeddings=vectors[s:e],
            )
    except Exception as exc:
        raise VectorDBError(f"Could not store chunks: {exc}") from exc


def delete_file(filename: str) -> None:
    """Remove all chunks that came from one file (used when a file changed)."""
    _get_collection().delete(where={"filename": filename})


def reset() -> None:
    """Remove every chunk but keep the collection itself.
    (Deleting the collection would leave an unused index folder behind in chroma_db/.)"""
    collection = _get_collection()
    try:
        ids = collection.get(include=[])["ids"]
        for start in range(0, len(ids), WRITE_BATCH_SIZE):
            collection.delete(ids=ids[start:start + WRITE_BATCH_SIZE])
    except Exception as exc:
        raise VectorDBError(f"Could not clear the collection: {exc}") from exc


def search(query_vector: list[float], k: int) -> list[tuple[Document, float]]:
    """Return up to k (chunk, relevance) pairs. Relevance = 1 - cosine distance (higher = closer)."""
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []
    try:
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise VectorDBError(f"Search failed: {exc}") from exc

    hits = zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    return [(Document(page_content=text, metadata=meta), 1 - dist) for text, meta, dist in hits]