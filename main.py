from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from rag.generator import generate_answer
from rag.indexer import index_documents
from rag.retriever import retrieve_relevant_chunks

app = FastAPI(title="RAG Pipeline API")

DOCUMENTS_DIR = "data/documents"
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/index")
def index(documents_dir: str = DOCUMENTS_DIR):
    chunk_count = index_documents(documents_dir)
    return {"status": "indexed", "chunk_count": chunk_count}


@app.post("/query")
def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    chunks = retrieve_relevant_chunks(request.question, top_k=request.top_k)
    return generate_answer(request.question, chunks)


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")
    dest = Path(DOCUMENTS_DIR) / file.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    dest.write_bytes(content)
    return {"status": "uploaded", "filename": file.filename}
