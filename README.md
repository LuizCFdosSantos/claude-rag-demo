# claude-rag-demo

A production-quality RAG (Retrieval Augmented Generation) pipeline that lets you ask natural language questions about any set of documents. It indexes your files into a vector database, retrieves the most semantically relevant passages at query time, and uses Claude to generate grounded, source-cited answers.

---

## How It Works

```
User question: "What were the main cost anomalies in Q3?"

         ┌─────────────────────────────────────────────┐
         │              RAG Pipeline                   │
         │                                             │
  Query ─┤─► Embed query ─► Search ChromaDB           │
         │                        │                   │
         │              Retrieve top-k chunks         │
         │                        │                   │
         │              Build prompt with context     │
         │                        │                   │
         │              Call Claude API               │
         │                        │                   │
         │              Return grounded answer ───────┤─► Answer
         └─────────────────────────────────────────────┘
```

**Indexing** (once, or on document update): load `.txt`, `.md`, `.pdf` → chunk into ~500-token windows → embed with `all-MiniLM-L6-v2` → store vectors in ChromaDB.

**Query** (every request): embed query → cosine similarity search → retrieve top-k chunks → call `claude-opus-4-7` with retrieved context → return answer + sources.

---

## Stack

| Component | Library | Role |
|---|---|---|
| LLM | `anthropic` + `claude-opus-4-7` | Answer generation |
| Vector DB | `chromadb` | Embedding storage and ANN search |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` | 384-dim text vectors |
| Tokenization | `tiktoken` `cl100k_base` | Accurate chunk sizing |
| API | `fastapi` + `uvicorn` | REST endpoints |
| Containers | Docker + Docker Compose | Reproducible deployment |

---

## Requirements

- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com/)
- Docker + Docker Compose (for containerised deployment only)

---

## Installation

### 1. Clone and enter the project

```bash
git clone <repo-url>
cd claude-rag-src
```

### 2. Create the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For running tests, also install test dependencies:

```bash
pip install -r requirements-test.txt
```

Or use the Makefile shortcut:

```bash
make install-dev
```

### 4. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set your API key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Running Locally

### Start the API server

```bash
source .venv/bin/activate
make run
# or directly:
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### Index your documents

Drop `.txt`, `.md`, or `.pdf` files into `data/documents/`, then:

```bash
make index
# or via the API:
curl -X POST http://localhost:8000/index
```

### Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the documents?", "top_k": 5}'
```

---

## API Reference

### `GET /health`

Health check.

```json
{"status": "healthy"}
```

---

### `POST /index`

Index all documents in `data/documents/`. Wipes and rebuilds the vector store.

**Query param:** `documents_dir` (optional, default: `data/documents`)

```json
{"status": "indexed", "chunk_count": 142}
```

---

### `POST /query`

Ask a question against the indexed documents.

**Body:**

```json
{
  "question": "What were the Q3 cost anomalies?",
  "top_k": 5
}
```

**Response:**

```json
{
  "answer": "According to the Q3 report...",
  "model": "claude-opus-4-7",
  "input_tokens": 1240,
  "output_tokens": 180,
  "retrieved_chunks": [
    {
      "source": "q3_report.pdf",
      "similarity": 0.91,
      "text_preview": "In Q3, the three largest anomalies were..."
    }
  ]
}
```

---

### `POST /upload`

Upload a document to `data/documents/`. Supported types: `.txt`, `.md`, `.pdf`.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@my_document.pdf"
```

```json
{"status": "uploaded", "filename": "my_document.pdf"}
```

After uploading, call `/index` to rebuild the vector store.

---

## Testing

The test suite is organised into three layers:

| Layer | Marker | Speed | Dependencies |
|---|---|---|---|
| Unit | `unit` | Fast (<1s) | None |
| Integration | `integration` | Medium (~5s) | Real embeddings, in-memory ChromaDB, mocked LLM |
| End-to-end | `e2e` | Slow | Real everything (requires API key) |

```bash
# All tests
make test

# By layer
make test-unit
make test-integration
make test-e2e

# With coverage report
make test-cov
```

Or run directly with pytest:

```bash
.venv/bin/pytest -v -m unit
.venv/bin/pytest -v -m integration
.venv/bin/pytest -v -m e2e
.venv/bin/pytest --cov=rag --cov-report=html
```

---

## Docker Deployment

### Build and start

```bash
cp .env.example .env   # set ANTHROPIC_API_KEY
make docker-up
# or:
docker-compose up -d --build
```

This starts two services:

| Service | Port | Description |
|---|---|---|
| `rag-api` | `8000` | FastAPI application |
| `chromadb` | `8001` | ChromaDB vector database |

### Stop

```bash
make docker-down
```

### View logs

```bash
make docker-logs
# or for a single service:
docker-compose logs -f rag-api
```

### Index documents inside Docker

```bash
# Copy documents into the volume first
cp my_docs/*.pdf data/documents/

# Then call the index endpoint
curl -X POST http://localhost:8000/index
```

---

## Project Structure

```
claude-rag-src/
├── rag/
│   ├── chroma.py       # ChromaDB client factory (dev/prod switching)
│   ├── indexer.py      # Document loading, chunking, embedding, storage
│   ├── retriever.py    # Query embedding and similarity search
│   └── generator.py   # Prompt building and Claude API call
├── tests/
│   ├── conftest.py     # Shared fixtures
│   ├── unit/           # Pure logic tests — no I/O
│   ├── integration/    # Real embeddings + in-memory ChromaDB
│   └── e2e/            # Full pipeline tests
├── data/
│   └── documents/      # Drop your files here
├── main.py             # FastAPI application
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── requirements-test.txt
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | **Required.** Your Anthropic API key |
| `ENVIRONMENT` | `development` | Set to `production` to use ChromaDB over HTTP |
| `CHROMA_HOST` | `chromadb` | ChromaDB hostname (production only) |
| `CHROMA_PORT` | `8001` | ChromaDB port (production only) |

In development, ChromaDB runs as a local persistent store in `chroma_db/`. In production (Docker), it connects to the `chromadb` service over HTTP.
