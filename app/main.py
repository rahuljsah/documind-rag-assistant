from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.ingestion import chunk_text, extract_text_from_bytes
from app.llm import build_generator
from app.retriever import HybridRetriever

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "sample_docs"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="DocuMind RAG Assistant",
    description="Offline-first hybrid BM25 + TF-IDF cosine RAG API with source citations.",
    version="1.0.0",
)

retriever = HybridRetriever()
generator = build_generator()


def seed_sample_docs() -> None:
    if not SAMPLE_DIR.exists():
        return
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        chunks = chunk_text(path.read_text(encoding="utf-8"), source=path.name, chunk_size=140, overlap=30)
        retriever.add_chunks(chunks)


seed_sample_docs()


class IngestTextRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=10)
    chunk_size: int = Field(default=140, ge=40, le=800)
    overlap: int = Field(default=30, ge=0, le=200)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=8)


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "provider": generator.provider_name,
        "documents": retriever.sources,
        "chunk_count": retriever.chunk_count,
    }


@app.get("/api/documents")
def list_documents() -> dict[str, object]:
    return {"sources": retriever.sources, "chunk_count": retriever.chunk_count}


@app.post("/api/ingest")
def ingest_text(payload: IngestTextRequest) -> dict[str, object]:
    if payload.overlap >= payload.chunk_size:
        raise HTTPException(status_code=400, detail="overlap must be smaller than chunk_size")
    retriever.remove_source(payload.source)
    chunks = chunk_text(
        payload.content,
        source=payload.source,
        chunk_size=payload.chunk_size,
        overlap=payload.overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found.")
    retriever.add_chunks(chunks)
    return {"source": payload.source, "chunks_added": len(chunks), "total_chunks": retriever.chunk_count}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    filename = file.filename or "uploaded.txt"
    data = await file.read()
    text = extract_text_from_bytes(filename, data)
    chunks = chunk_text(text, source=filename, chunk_size=140, overlap=30)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract text from uploaded file.")
    retriever.remove_source(filename)
    retriever.add_chunks(chunks)
    return {"source": filename, "chunks_added": len(chunks), "total_chunks": retriever.chunk_count}


@app.delete("/api/documents/{source}")
def delete_document(source: str) -> dict[str, object]:
    removed = retriever.remove_source(source)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"removed_chunks": removed, "total_chunks": retriever.chunk_count}


@app.post("/api/query")
def query_docs(payload: QueryRequest) -> dict[str, object]:
    hits = retriever.search(payload.question, top_k=payload.top_k)
    answer = generator.generate(payload.question, hits)
    return {
        "question": payload.question,
        "provider": generator.provider_name,
        "answer": answer,
        "citations": [
            {
                "chunk_id": hit.chunk.chunk_id,
                "source": hit.chunk.source,
                "score": hit.score,
                "bm25_score": hit.bm25_score,
                "cosine_score": hit.cosine_score,
                "excerpt": hit.chunk.text[:320],
            }
            for hit in hits
        ],
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
