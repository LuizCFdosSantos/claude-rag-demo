import tiktoken
from pathlib import Path
from typing import List

import pypdf
from sentence_transformers import SentenceTransformer

from rag.chroma import get_chroma_client

EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
TOKENISER = tiktoken.get_encoding("cl100k_base")


def load_document(file_path: str) -> str:
    path = Path(file_path)
    if path.suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8")
    elif path.suffix == ".pdf":
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            return "\n".join(page.extract_text() for page in reader.pages)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    tokens = TOKENISER.encode(text)
    if not tokens:
        return []
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunks.append(TOKENISER.decode(tokens[start:end]))
        start += chunk_size - chunk_overlap
    return chunks


def index_documents(documents_dir: str = "data/documents") -> int:
    client = get_chroma_client()
    try:
        client.delete_collection("documents")
    except Exception:
        pass
    collection = client.create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
    )
    all_chunks, all_metadata, all_ids = [], [], []
    chunk_id = 0
    for file_path in Path(documents_dir).glob("**/*"):
        if file_path.suffix not in (".txt", ".md", ".pdf"):
            continue
        text = load_document(str(file_path))
        chunks = chunk_text(text)
        for idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadata.append({"source": file_path.name, "chunk_index": idx})
            all_ids.append(f"chunk_{chunk_id}")
            chunk_id += 1
    if not all_chunks:
        return 0
    embeddings = EMBEDDING_MODEL.encode(
        all_chunks,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()
    collection.add(
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=all_metadata,
        ids=all_ids,
    )
    return len(all_chunks)
