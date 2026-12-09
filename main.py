
import argparse
import logging
import sys

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

import config
import rag_pipeline
from embedder import ModelNotFoundError, OllamaUnavailableError
from vector_db import VectorDBError

logger = logging.getLogger("main")


# ---------------------------------------------------------------- FastAPI app
class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)  

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


def create_app() -> FastAPI:
    app = FastAPI(title="RAG Customer Support")
    app.mount("/static", StaticFiles(directory=config.BASE_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=config.BASE_DIR / "templates")

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return templates.TemplateResponse(request, "chat.html")

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        
        try:
            return rag_pipeline.ask(body.question, [m.model_dump() for m in body.history])
        except (OllamaUnavailableError, ModelNotFoundError, VectorDBError) as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception:
            logger.exception("Unexpected error while answering")
            raise HTTPException(status_code=500, detail="Something went wrong while generating the answer.")

    @app.get("/api/health")
    def health():
        status = rag_pipeline.get_status()
        return JSONResponse(status, status_code=200 if status["ready"] else 503)

    return app


app = create_app()


# ------------------------------------------------------------------ CLI commands
def print_ingest_result(result: dict) -> None:
    print(f"Documents loaded : {result['documents_loaded']}")
    print(f"Files indexed    : {', '.join(result['files_indexed']) or 'none (nothing new)'}")
    print(f"Files unchanged  : {', '.join(result['files_unchanged']) or 'none'}")
    print(f"Chunks added     : {result['chunks_added']}")
    print(f"Total chunks     : {result['total_chunks']}")


def cmd_ingest() -> None:
    print_ingest_result(rag_pipeline.ingest())


def cmd_rebuild() -> None:
    print("Clearing the vector database and re-indexing all documents...")
    print_ingest_result(rag_pipeline.rebuild())


def cmd_status() -> None:
    s = rag_pipeline.get_status()
    print(f"Ollama running   : {'yes' if s['ollama_running'] else 'NO'}")
    for key, label in (("embedding_model", "Embedding model"), ("generation_model", "Generation model")):
        print(f"{label:<17}: {s[key]['name']} ({'installed' if s[key]['installed'] else 'NOT installed'})")
    print(f"Vector database  : {'ok' if s['vector_db']['ok'] else 'ERROR'}, {s['vector_db']['chunks']} chunks")
    for problem in s["problems"]:
        print(f"  ! {problem}")
    print("Ready to serve." if s["ready"] else "Not ready.")


def cmd_serve() -> None:
    s = rag_pipeline.get_status()
    for problem in s["problems"]:  
        print(f"Warning: {problem}")
    print(f"Open http://{config.HOST}:{config.PORT} in your browser (Ctrl+C to stop).")
    uvicorn.run(app, host=config.HOST, port=config.PORT)


COMMANDS = {"ingest": cmd_ingest, "serve": cmd_serve, "rebuild": cmd_rebuild, "status": cmd_status}


def main() -> int:
    parser = argparse.ArgumentParser(description="Local RAG customer-support chatbot")
    parser.add_argument("command", choices=COMMANDS, help="ingest | serve | rebuild | status")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        COMMANDS[args.command]()
    except (OllamaUnavailableError, ModelNotFoundError, VectorDBError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
