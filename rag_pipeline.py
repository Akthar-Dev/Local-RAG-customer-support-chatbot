
import logging

import config
import vector_db
from embedder import embed_chunks, get_installed_models, is_model_installed
from embedder import ModelNotFoundError, OllamaUnavailableError
from generator import generate_answer, rewrite_question
from loader import load_documents
from retriever import retrieve
from splitters import split_documents
from vector_db import VectorDBError

logger = logging.getLogger(__name__)

NO_INFO_MESSAGE = (
    "I'm sorry, I couldn't find information about that in the company documents. "
    "Please try rephrasing your question or contact our support team directly."
)


def _format_sources(docs) -> list[dict]:
    """Unique {filename, page} entries for the chunks that were used (page is None if not a PDF)."""
    sources, seen = [], set()
    for doc in docs:
        entry = (doc.metadata.get("filename"), doc.metadata.get("page"))
        if entry not in seen:
            seen.add(entry)
            sources.append({"filename": entry[0], "page": entry[1]})
    return sources


def ask(question: str, history: list[dict] | None = None) -> dict:
    """Answer a question. Returns {'answer': str, 'sources': [{'filename', 'page'}]}."""
    if vector_db.count() == 0:
        raise VectorDBError("The knowledge base is empty. Run 'python main.py ingest' first.")

    standalone = rewrite_question(question, history)        
    docs = retrieve(standalone)                            
    if not docs:
        return {"answer": NO_INFO_MESSAGE, "sources": []}   
    answer = generate_answer(standalone, docs, history)    
    return {"answer": answer, "sources": _format_sources(docs)}


def ingest() -> dict:
    """Index new or changed files; skip files that are already indexed and unchanged."""
    documents = load_documents()
    indexed = vector_db.get_indexed_files()
    current = {d.metadata["filename"]: d.metadata["file_hash"] for d in documents}

    to_index = [name for name, file_hash in current.items() if indexed.get(name) != file_hash]
    for name in to_index:
        if name in indexed:               
            vector_db.delete_file(name)

    chunks = split_documents([d for d in documents if d.metadata["filename"] in to_index])
    if chunks:
        vector_db.add_chunks(chunks, embed_chunks(chunks))

    return {
        "documents_loaded": len(documents),
        "files_indexed": sorted(to_index),
        "files_unchanged": sorted(set(current) - set(to_index)),
        "chunks_added": len(chunks),
        "total_chunks": vector_db.count(),
    }


def rebuild() -> dict:
    """Clear the collection and index every document again."""
    vector_db.reset()
    return ingest()


def get_status() -> dict:
    """Report Ollama, model and vector database availability. Never raises."""
    status = {
        "ollama_running": False,
        "embedding_model": {"name": config.EMBEDDING_MODEL, "installed": False},
        "generation_model": {"name": config.GENERATION_MODEL, "installed": False},
        "vector_db": {"ok": False, "chunks": 0},
        "ready": False,
        "problems": [],
    }
    try:
        installed = get_installed_models()
        status["ollama_running"] = True
        for key in ("embedding_model", "generation_model"):
            name = status[key]["name"]
            status[key]["installed"] = is_model_installed(name, installed)
            if not status[key]["installed"]:
                status["problems"].append(f"Model '{name}' is not installed. Run: ollama pull {name}")
    except (OllamaUnavailableError, ModelNotFoundError) as exc:
        status["problems"].append(str(exc))
    except Exception as exc:
        status["problems"].append(f"Could not check Ollama: {exc}")

    try:
        status["vector_db"] = {"ok": True, "chunks": vector_db.count()}
        if status["vector_db"]["chunks"] == 0:
            status["problems"].append("The knowledge base is empty. Run: python main.py ingest")
    except Exception as exc:
        status["problems"].append(f"Vector database error: {exc}")

    status["ready"] = not status["problems"]
    return status
