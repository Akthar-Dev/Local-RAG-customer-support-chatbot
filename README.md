# Local RAG Customer Support Chatbot

A customer-support chatbot that answers questions from a company's own documents (PDF, TXT, CSV).
It uses Retrieval-Augmented Generation (RAG) and runs **entirely on your computer**: both the embedding
model and the answer-writing model are served by [Ollama](https://ollama.com), so no document text,
question or answer is sent to a cloud service.

<!-- Add a screenshot of the chat page here, e.g. ![Chat page](docs/screenshot.png) -->

## Features

- Reads PDF, TXT and CSV files and keeps track of where each passage came from (file name and PDF page)
- Finds the most relevant passages with semantic (vector) search instead of sending every document to the model
- Answers only from the retrieved passages; says so when the documents don't contain the answer
- Shows the source files and pages under every answer
- Handles follow-up questions such as "What are their pricing details?"
- Stores the index on disk, so restarting the app doesn't require re-processing documents
- Detects new and changed files (SHA-256 file hashes), so re-ingesting only processes what changed
- Clear error messages when Ollama isn't running, a model is missing, or the knowledge base is empty
- Plain HTML, CSS and JavaScript front end (no framework)

## Tech stack

| Component | Technology |
|---|---|
| Language | Python 3.12 / 3.13 |
| Document loading and splitting | LangChain (`DirectoryLoader`, `PyPDFLoader`, `TextLoader`, `CSVLoader`, `RecursiveCharacterTextSplitter`) |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector database | ChromaDB (persistent, local) |
| Answer generation | `llama3.2` via Ollama (`ChatOllama`) |
| Backend | FastAPI + Uvicorn |
| Frontend | HTML, CSS, JavaScript |

## How it works

```
Ingestion (command line, run when documents change)
  data/ -> loader.py -> splitters.py -> embedder.py -> vector_db.py (ChromaDB)

Answering (every chat message)
  question -> rewrite follow-up -> embed question -> search ChromaDB (top-k)
           -> relevant chunks + question -> Llama 3.2 -> answer + sources
```

Documents are never loaded or embedded while answering; only the question is embedded.

## Project structure

```
RAG-Customer-Support/
|-- data/                 your PDF, TXT, CSV documents
|-- chroma_db/            vector database (created automatically)
|-- templates/chat.html   chat page
|-- static/               style.css, script.js
|-- loader.py             reads documents
|-- splitters.py          splits documents into chunks
|-- embedder.py           embeddings through Ollama
|-- vector_db.py          ChromaDB storage and search
|-- retriever.py          finds relevant chunks for a question
|-- generator.py          asks Llama 3.2 for the answer
|-- rag_pipeline.py       connects everything (ask / ingest / rebuild / status)
|-- config.py             all settings
|-- main.py               command-line interface + FastAPI app
|-- requirements.txt
`-- .env                  optional setting overrides
```

## Requirements

- Python 3.12 or 3.13
- [Ollama](https://ollama.com/download) installed and running
- The two models:

```
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows cmd:         .venv\Scripts\activate.bat
# macOS / Linux:       source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Check that Ollama and the models are reachable
python main.py status
```

## Usage

1. Put your documents in the `data/` folder. The repository includes a small sample dataset there (see [Sample data](#sample-data)); delete it and add your own files to use the chatbot for your company.
2. Index them:

   ```bash
   python main.py ingest
   ```

3. Start the app:

   ```bash
   python main.py serve
   ```

4. Open http://127.0.0.1:8000 and ask questions.

### Commands

| Command | What it does |
|---|---|
| `python main.py ingest` | Indexes new or changed files and skips unchanged ones |
| `python main.py serve` | Starts the web server and chat page (does not ingest) |
| `python main.py rebuild` | Clears the database and indexes every file again |
| `python main.py status` | Reports Ollama, model and database availability |

### Managing documents

| Situation | What to do |
|---|---|
| Add files | Copy into `data/`, run `ingest` |
| Edit or replace a file | Save over it, run `ingest` |
| Delete files | Delete from `data/`, run `rebuild` (`ingest` does not remove chunks of deleted files) |
| Change chunk size or embedding model | Edit `.env`, run `rebuild` |

## Sample data

`data/` contains a small demo dataset about Microsoft's public consumer information (company overview, accounts,
privacy, services agreement, Microsoft 365, Azure, Copilot and more). The same 28 short reference texts are provided
in all three supported formats (`.txt`, `.csv`, `.pdf`) to show that each format loads correctly.

The texts are concise paraphrases written from Microsoft's public web pages. They are **not official Microsoft
content**, are not legal advice, and may be out of date; each entry lists the official source URL it was based on.
This project is not affiliated with or endorsed by Microsoft.

Because the same content exists in three files, an answer may list the same fact from three sources. With your own
documents you normally keep a single copy of each.

Example questions to try:

| Question | Expected answer |
|---|---|
| Where is Microsoft headquartered? | Redmond, Washington (moved there in 1986) |
| When was Microsoft founded? | 1975 |
| How long does the account recovery form take? | The result is emailed, generally within 24 hours |
| Can support agents send me a password reset link? | No |
| What is Azure? / What services does it include? | A cloud platform; compute, storage, networking, databases, AI and more |
| How much does Microsoft 365 Family cost? | Not in the documents, so the bot says the information is not available |

## Configuration

Settings live in `config.py`. Most can be overridden in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama address |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `GENERATION_MODEL` | `llama3.2` | Answer model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | Chunking |
| `RETRIEVAL_K` | `4` | Chunks retrieved per question |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.3` | Minimum relevance (0 to 1) for a chunk to be used |
| `MAX_HISTORY_TURNS` | `3` | Past Q&A pairs used for follow-ups |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server address |

If the bot says "not found" although the answer is in your documents, lower `RETRIEVAL_SCORE_THRESHOLD`
(for example `0.2`) or raise `RETRIEVAL_K`. If answers contain unrelated information, raise the threshold.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Body: `{"question": "...", "history": [...]}` (history optional). Returns `{"answer": "...", "sources": [{"filename": "...", "page": 2}]}` |
| `GET /api/health` | Returns component status; HTTP 200 when ready, 503 otherwise |

## Limitations

- Deleted files are only removed from the index by `rebuild`
- Questions that ask two unrelated things at once can retrieve poorly; ask one thing at a time
- Search is semantic only (no keyword or hybrid search), so exact codes or IDs may match less reliably
- Answer quality depends on the local model; a larger model (for example `llama3.1:8b`) can help
- Chat history lives in the browser tab only
- There is no login; the server listens on `127.0.0.1` only. Add authentication before exposing it to a network

## Data and privacy

Everything runs locally, and nothing you ask or index is sent to a cloud service. Only add documents you are
allowed to use. If you publish your own copy of this repository, do not include confidential or copyrighted
documents in `data/`.

## License

No license has been chosen yet. Add a `LICENSE` file (for example MIT) before publishing if you want others to reuse the code.