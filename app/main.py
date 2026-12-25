import logging
import os
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import settings
from app.data_loader import SUPPORTED_EXTENSIONS
from app.rag_engine import RAGEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(
    title="Multi-Document RAG Q&A API",
    description="Upload PDF, TXT, CSV, or DOCX files and query them using FAISS vector search and Groq LLMs.",
    version="1.0.0",
)

rag_engine: Optional[RAGEngine] = None


def get_engine() -> RAGEngine:
    global rag_engine
    if rag_engine is None:
        rag_engine = RAGEngine()
    return rag_engine


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Question to ask your indexed documents")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of chunks to retrieve")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "multi-doc-rag-api"}


@app.get("/documents")
def list_documents():
    engine = get_engine()
    return {
        "indexed_files": engine.vectorstore.list_sources(),
        "total_chunks": engine.vectorstore.total_chunks(),
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    os.makedirs(settings.DATA_DIR, exist_ok=True)
    safe_name = Path(file.filename).name
    dest_path = os.path.join(settings.DATA_DIR, safe_name)

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        engine = get_engine()
        chunks_added = engine.ingest_file(dest_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {exc}") from exc

    return {
        "filename": safe_name,
        "chunks_indexed": chunks_added,
        "total_chunks": engine.vectorstore.total_chunks(),
    }


@app.post("/ask")
def ask_question(payload: AskRequest):
    engine = get_engine()
    try:
        return engine.ask(query=payload.query, top_k=payload.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc
