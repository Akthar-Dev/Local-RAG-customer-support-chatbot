
from langchain_core.documents import Document

import config
import vector_db
from embedder import embed_query


def retrieve(
    query: str,
    k: int = config.RETRIEVAL_K,
    score_threshold: float = config.RETRIEVAL_SCORE_THRESHOLD,
) -> list[Document]:
    """Return the top-k chunks for the query whose relevance meets the threshold.
    Each returned chunk has its relevance stored in metadata['score']."""
    hits = vector_db.search(embed_query(query), k)

    relevant = []
    for doc, score in hits:
        if score >= score_threshold:
            doc.metadata["score"] = round(score, 3)
            relevant.append(doc)
    return relevant
