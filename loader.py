
import hashlib
import logging
from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)

LOADERS = {
    "*.pdf": (PyPDFLoader, {}),
    "*.txt": (TextLoader, {"encoding": "utf-8"}),
    "*.csv": (CSVLoader, {"encoding": "utf-8"}),
}


def _warn_unsupported_files(data_dir: Path) -> None:
    """Log a warning for every file the app does not know how to read."""
    for path in sorted(data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
            logger.warning("Skipping unsupported file: %s", path.name)


def _file_hash(path: str) -> str:
    """SHA-256 of the file contents; used to detect new or changed files."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _add_metadata(doc: Document, hashes: dict[str, str]) -> Document:
    """Add filename and file hash; make PDF page numbers 1-based for display."""
    source = doc.metadata.get("source", "")
    doc.metadata["filename"] = Path(source).name
    if source not in hashes:  
        hashes[source] = _file_hash(source)
    doc.metadata["file_hash"] = hashes[source]
    if "page" in doc.metadata:  
        doc.metadata["page"] = int(doc.metadata["page"]) + 1
    return doc


def load_documents(data_dir: Path = config.DATA_DIR) -> list[Document]:
    """Load every supported file in data_dir and return LangChain Documents."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. Create it and add your documents."
        )

    _warn_unsupported_files(data_dir)

    documents: list[Document] = []
    for pattern, (loader_cls, loader_kwargs) in LOADERS.items():
        loader = DirectoryLoader(
            str(data_dir),
            glob=pattern,
            loader_cls=loader_cls,
            loader_kwargs=loader_kwargs,
            silent_errors=True,  
        )
        try:
            documents.extend(loader.load())
        except Exception as exc:  
            logger.error("Could not load %s files: %s", pattern, exc)

   
    hashes: dict[str, str] = {}
    non_empty = [_add_metadata(d, hashes) for d in documents if d.page_content.strip()]
    skipped = len(documents) - len(non_empty)
    if skipped:
        logger.warning("Skipped %d empty document(s)/page(s).", skipped)

    if not non_empty:
        logger.warning("No readable content found in %s.", data_dir)
    return non_empty
