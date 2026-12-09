

import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# --- Ollama (local models) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "llama3.2")
GENERATION_TEMPERATURE = float(os.getenv("GENERATION_TEMPERATURE", "0.1"))  

# --- Documents ---
DATA_DIR = BASE_DIR / "data"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv"}

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# --- ChromaDB ---
CHROMA_DIR = BASE_DIR / "chroma_db"
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "company_docs")

# --- Retrieval ---
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))  

RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.3"))

# --- Conversation ---
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "3"))  

# --- Web server ---
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
