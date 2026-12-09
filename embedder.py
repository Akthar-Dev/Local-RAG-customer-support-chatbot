

from functools import lru_cache

import httpx
import ollama
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

import config

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32  


class OllamaUnavailableError(RuntimeError):
    """Ollama is not running or not reachable."""


class ModelNotFoundError(RuntimeError):
    """A required model is not installed in Ollama."""


def translate_ollama_error(exc: Exception, model: str) -> Exception:
    """Turn low-level Ollama/network errors into clear, actionable messages."""
    if isinstance(exc, ollama.ResponseError) and exc.status_code == 404:
        return ModelNotFoundError(
            f"Model '{model}' is not installed in Ollama. Run: ollama pull {model}"
        )
    if isinstance(exc, (httpx.ConnectError, ConnectionError)):
        return OllamaUnavailableError(
            f"Cannot reach Ollama at {config.OLLAMA_BASE_URL}. "
            "Make sure the Ollama app is running."
        )
    return exc


def get_installed_models() -> list[str]:
    """Return the names of models installed in Ollama (e.g. 'llama3.2:latest')."""
    try:
        response = ollama.Client(host=config.OLLAMA_BASE_URL).list()
    except Exception as exc:
        raise translate_ollama_error(exc, "") from exc
    return [m.model for m in response.models]


def is_model_installed(model: str, installed: list[str]) -> bool:
    """True if 'model' (with or without a ':tag') is in the installed list."""
    return any(name == model or name.split(":")[0] == model for name in installed)


@lru_cache(maxsize=1)
def _get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)


def embed_chunks(chunks: list[Document]) -> list[list[float]]:
    """Embed document chunks; returns one vector per chunk, in the same order."""
    texts = [DOCUMENT_PREFIX + c.page_content for c in chunks]
    vectors: list[list[float]] = []
    try:
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(_get_embeddings().embed_documents(texts[start:start + BATCH_SIZE]))
    except Exception as exc:
        raise translate_ollama_error(exc, config.EMBEDDING_MODEL) from exc
    return vectors


def embed_query(query: str) -> list[float]:
    """Embed a user question with the same model used for the documents."""
    try:
        return _get_embeddings().embed_query(QUERY_PREFIX + query)
    except Exception as exc:
        raise translate_ollama_error(exc, config.EMBEDDING_MODEL) from exc
