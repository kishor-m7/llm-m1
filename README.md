# Multi-Provider LLM Service & Grounded RAG

A FastAPI backend and React frontend providing a unified interface to **Google Gemini**, **Groq**, and **NVIDIA NIM** via the `AsyncOpenAI` client, featuring automatic fallback routing, Server-Sent Events (SSE) streaming, Pydantic-validated structured extraction, SQLite TTL caching, and a hybrid **ChromaDB + BM25 + CrossEncoder** RAG pipeline.

## Architecture

```mermaid
flowchart LR
    Client["Client Apps / Swagger UI / Frontend"] --> API["FastAPI App (main.py)"]
    API --> ChatRoute["POST /chat (SSE Stream)"]
    API --> ExtractRoute["POST /extract (JSON Extraction)"]
    API --> RagRoute["POST /rag/answer (Grounded RAG)"]
    API --> CacheRoute["GET /cache/stats & POST /cache/cleanup"]

    ChatRoute --> Cache["SQLite TTL Cache (cache.py / cache.db)"]
    ExtractRoute --> Cache

    ChatRoute --> Router["Fallback Router (router.py)"]
    ExtractRoute --> Router
    RagRoute --> AnswerGen["AnswerGenerator (rag/answer.py)"]

    AnswerGen --> Retriever["Hybrid Retriever: ChromaDB + BM25 RRF (rag/retriever.py)"]
    Retriever --> VectorDB["ChromaDB (vector_db/chroma.sqlite3)"]
    AnswerGen --> Reranker["CrossEncoder Reranker (rag/reranker.py)"]
    AnswerGen --> Router

    Router -->|Priority 1| Gemini["Gemini (AsyncOpenAI)"]
    Router -->|Priority 2| Groq["Groq (AsyncOpenAI)"]
    Router -->|Priority 3| Nvidia["NVIDIA NIM (AsyncOpenAI)"]
```

## Features

- **Unified Multi-Provider Client & Fallback Routing (`providers.py`, `router.py`)**: Uses `AsyncOpenAI` with provider-specific `base_url` values and routes requests in strict `Gemini -> Groq -> NVIDIA` order for both synchronous and streaming calls.
- **Streaming Chat (`POST /chat`)**: Streams SSE chunks (`start`, `token`, `done`, `error`, `[DONE]`) with SQLite cache replay on repeat queries.
- **Structured Payment Extraction (`POST /extract`)**: Extracts `{"payments": [{"name", "amount", "currency", "date"}]}` validated via Pydantic (`ExtractedData` / `Payment`) with IST (`Asia/Kolkata`) relative-date resolution.
- **Grounded Document Q&A (`POST /rag/answer`)**:
  - **PDF Parsing (`rag/parser.py`)**: Extracts prose and structured `TABLE N:` blocks using `pdfplumber` and `pypdf`.
  - **Chunking (`rag/chunker.py`)**: Word-based overlapping chunks (`chunk_size=120`, `overlap=30`).
  - **Embeddings (`rag/embeddings.py`)**: L2-normalized local embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
  - **Vector Store (`rag/vector_store.py`)**: Persistent ChromaDB collection (`deep_learning_models` in `vector_db/chroma.sqlite3`, cosine distance).
  - **Hybrid Retrieval + Reranking (`rag/retriever.py`, `rag/reranker.py`)**: Fuses dense ChromaDB search and `BM25Okapi` via Reciprocal Rank Fusion (`rrf_k=60`, `top_k=20`), then reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2` down to `top_k=5`.
  - **Refusal Guard (`rag/answer.py`)**: `_is_refusal()` detects insufficient-evidence / out-of-scope refusals so no `Sources:` footer or `sources` list is attached when a question cannot be answered from the document.
- **SQLite Response Cache (`cache.py`)**: SHA-256 keyed cache (`cache.db`) with configurable `CACHE_TTL`, `/cache/stats`, and `/cache/cleanup`.

## Project Structure

```text
llm-m1/
├── README.md
└── llm-service/
    ├── backend/
    │   ├── main.py                  # FastAPI entrypoint (/, /health, /chat, /extract, /rag/answer, /cache/*)
    │   ├── config.py                # Loads Gemini, Groq, and NVIDIA ProviderConfig from .env
    │   ├── providers.py             # AsyncOpenAI client wrapper (generate_response, stream_response)
    │   ├── router.py                # Priority fallback router (Gemini -> Groq -> NVIDIA)
    │   ├── cache.py                 # SQLite TTL cache (cache.db)
    │   ├── schemas.py               # Pydantic request/response schemas
    │   ├── rag/
    │   │   ├── parser.py            # pdfplumber + pypdf extraction
    │   │   ├── chunker.py           # Overlapping word-based chunker (120 words, 30 overlap)
    │   │   ├── embeddings.py        # SentenceTransformer (all-MiniLM-L6-v2)
    │   │   ├── vector_store.py      # ChromaDB PersistentClient (deep_learning_models)
    │   │   ├── retriever.py         # ChromaDB + BM25Okapi + RRF
    │   │   ├── reranker.py          # CrossEncoder (ms-marco-MiniLM-L-6-v2)
    │   │   ├── prompts.py           # Grounded RAG system/user prompts
    │   │   ├── answer.py            # AnswerGenerator with _is_refusal() citation guard
    │   │   └── ingest.py            # CLI script to ingest PDF into ChromaDB
    │   ├── data/documents/
    │   │   └── Module_VI_Deep learning Models.pdf
    │   ├── vector_db/
    │   │   └── chroma.sqlite3       # Prebuilt ChromaDB index (57 chunks)
    │   ├── tests/                   # Unit & API tests (85 tests)
    │   ├── eval.py                  # Retrieval Hit@5 & unanswerable evaluation script
    │   ├── golden.json              # 30 evaluation cases for Module_VI_Deep learning Models.pdf
    │   ├── report.md                # Evaluation report template
    │   ├── run_benchmark.py         # Provider latency & TTFT benchmark
    │   ├── pyproject.toml / uv.lock / requirements.txt
    │   ├── Dockerfile
    │   └── .env.example
    └── frontend/
        ├── src/
        │   ├── api/client.js
        │   └── components/          # ChatPlayground, ExtractPlayground, DocumentQA, Header, ProviderStatusPanel
        ├── package.json
        └── vite.config.js
```

## Setup & Configuration

1. Copy `.env.example` to `.env` inside `llm-service/backend/` and fill in your API keys:
   ```powershell
   cd llm-service\backend
   copy .env.example .env
   ```
   Key variables in `.env`:
   - `GEMINI_API_KEY`, `GEMINI_BASE_URL`, `GEMINI_MODEL`
   - `GROQ_API_KEY`, `GROQ_BASE_URL`, `GROQ_MODEL`
   - `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL`
   - `CACHE_TTL` (default: `3600`)

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   *(Or `uv sync --group dev --no-install-project` when using `uv`.)*

## Running & Testing

### 1. Run Unit & API Tests
From `llm-service/backend`:
```powershell
python -m pytest -q
```

### 2. Re-index PDF into ChromaDB
From `llm-service/backend`:
```powershell
python -u -m rag.ingest
```

### 3. Run the Backend Server
From `llm-service/backend`:
```powershell
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Run Retrieval Evaluation (Optional)
From `llm-service/backend`:
```powershell
python eval.py
python eval.py --check-unanswerable
```

### 5. Run the Frontend (Optional)
From `llm-service/frontend`:
```powershell
npm install
npm run dev
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service status and doc links |
| `GET` | `/health` | Health status and configured provider names |
| `POST` | `/chat` | Streaming SSE chat with SQLite caching and provider fallback |
| `POST` | `/extract` | Structured JSON extraction of `payments` (`name`, `amount`, `currency`, `date`) |
| `POST` | `/rag/answer` | Hybrid RAG Q&A over indexed documents with verified page citations |
| `GET` | `/cache/stats` | SQLite cache entry counts and TTL stats |
| `POST` | `/cache/cleanup` | Remove expired entries from `cache.db` |

## Docker

From `llm-service/backend`:
```powershell
docker build -t llm-service-backend .
docker run --rm -p 8000:8000 --env-file .env llm-service-backend
```
