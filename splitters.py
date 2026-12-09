
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into chunks. Each chunk keeps its original metadata
    (source, filename, page), so answers can cite where the text came from."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)
