# Multi-Provider LLM Service (Milestone M1)

A production-style, modular **LLM Gateway** built with FastAPI and Python 3.12 that gives multiple client applications a unified interface to Google Gemini, Groq, and NVIDIA NIM with automatic fallback routing, Server-Sent Events (SSE) streaming, Pydantic-validated structured extraction, and TTL response caching.

## 1. Project Overview

Instead of coupling every application directly to a single AI vendor SDK, this service centralizes LLM communication behind a reusable REST and SSE gateway:

- **Primary Provider**: Google Gemini (`gemini-2.5-flash`)
- **First Fallback**: Groq (`llama-3.3-70b-versatile`)
- **Second Fallback**: NVIDIA NIM (`meta/llama-3.1-8b-instruct`)

If Gemini fails (timeout, rate limit, auth error, or outage), the router automatically falls back to Groq, and if Groq fails, to NVIDIA—while redacting API keys from all logs and error payloads.

## 2. Architecture Diagram

```mermaid
flowchart LR
    Client["Client Apps / React Dashboard"] --> API["FastAPI Gateway (app/main.py)"]
    API --> ChatRoute["POST /chat (SSE & JSON)"]
    API --> ExtractRoute["POST /extract (Validated JSON)"]
    API --> SysRoute["GET /health & GET /models"]

    ChatRoute --> Cache["In-Memory TTL Cache (cache.py)"]
    ExtractRoute --> Cache

    ChatRoute --> Router["Fallback Router (router.py)"]
    ExtractRoute --> Router

    Router -->|Priority 1| Gemini["Gemini Provider (google-genai)"]
    Router -->|Priority 2| Groq["Groq Provider (groq SDK)"]
    Router -->|Priority 3| Nvidia["NVIDIA Provider (HTTPX / NIM)"]
```

## 3. Features

- **Streaming & Non-Streaming Chat (`POST /chat`)**: Incremental token streaming via Server-Sent Events (`metadata`, `chunk`, `done`, `error`) plus a synchronous JSON mode for testing.
- **Structured Information Extraction (`POST /extract`)**: Converts unstructured text into Pydantic-validated JSON (`name`, `amount`, `date`), strips accidental markdown code fences, tracks `missing_fields`, and rejects unstructured prose.
- **Centralized Fallback Routing**: Sequential `Gemini -> Groq -> NVIDIA` execution with timeout handling, rate-limit classification, provider attribution, and secret redaction.
- **Normalized TTL Response Cache**: SHA-256 keyed in-memory LRU/TTL cache with hit/miss tracking; never caches failed responses or incomplete streams.
- **Operational Endpoints**: `GET /health` for Render health checks and cache stats, and `GET /models` for non-sensitive provider availability.
- **Bonus Frontend Dashboard**: React + Vite + Tailwind CSS LLM Control Center with Render cold-start wake-up indicator, streaming playground, extraction tester, and live provider/latency telemetry.

## 4. Technology Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic, HTTPX, `python-dotenv`
- **AI Providers**: `google-genai` (Google Gemini), `groq` (Groq API), HTTPX OpenAI-compatible client (NVIDIA NIM)
- **Testing**: `pytest`, `pytest-asyncio`, Python `unittest`, FastAPI `TestClient`
- **Deployment**: Docker, Render (backend), Vercel (frontend)
- **Frontend (Bonus)**: React 18, Vite 5, Tailwind CSS 3

## 5. Project Folder Structure

```text
llm-service/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── main.py
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── chat.py
│   │   │   └── extract.py
│   │   ├── providers/
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   ├── gemini.py
│   │   │   ├── groq.py
│   │   │   └── nvidia.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── router.py
│   │   │   └── cache.py
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── request.py
│   ├── scripts/
│   │   └── benchmark_latency.py
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_endpoints.py
│   │   ├── test_providers.py
│   │   └── test_router_and_cache.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .dockerignore
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api/client.js
│   │   ├── components/
│   │   │   ├── ChatPlayground.jsx
│   │   │   ├── ExtractPlayground.jsx
│   │   │   ├── Header.jsx
│   │   │   └── ProviderStatusPanel.jsx
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   ├── vercel.json
│   ├── vite.config.js
│   └── .env.example
├── .gitignore
└── README.md
```

## 6. Installation Instructions

### Backend (Windows PowerShell)

```powershell
cd llm-service\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Backend (macOS / Linux)

```bash
cd llm-service/backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### Frontend (Bonus Dashboard)

```powershell
cd llm-service\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

## 7. Environment Variable Setup

Edit `backend/.env` (never commit this file to GitHub):

```env
APP_ENV=development
LOG_LEVEL=INFO
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

GEMINI_API_KEY=your_real_gemini_key
GROQ_API_KEY=your_real_groq_key
NVIDIA_API_KEY=your_real_nvidia_key

GEMINI_MODEL=gemini-2.5-flash
GROQ_MODEL=llama-3.3-70b-versatile
NVIDIA_MODEL=meta/llama-3.1-8b-instruct
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1

PROVIDER_TIMEOUT_SECONDS=30.0
CACHE_TTL_SECONDS=300
CACHE_MAX_SIZE=500
```

For the frontend (`frontend/.env`):

```env
VITE_API_URL=http://127.0.0.1:8000
```

## 8. API Endpoint Documentation

### `GET /health`
Returns server health, environment, UTC timestamp, and cache statistics.

### `GET /models`
Returns the fallback priority order and whether each provider has an API key configured (never exposes secrets).

### `POST /chat`
Request body:

```json
{
  "message": "Explain machine learning",
  "stream": true
}
```

- When `stream: true`: returns `text/event-stream` with `metadata`, incremental `chunk`, and `done` SSE events.
- When `stream: false`: returns JSON containing `response`, `provider`, `model`, `latency_ms`, `cached`, `fallback_used`, and `attempted_providers`.

### `POST /extract`
Request body:

```json
{
  "text": "Rahul paid 500 rupees on 3 Dec."
}
```

Response body:

```json
{
  "name": "Rahul",
  "amount": 500,
  "date": "3 Dec",
  "provider": "gemini",
  "model": "gemini-2.5-flash",
  "latency_ms": 412.5,
  "cached": false,
  "fallback_used": false,
  "missing_fields": []
}
```

## 9. Local Testing Instructions

### Automated Tests (Mocked Providers — Zero Quota Usage)

From `llm-service/backend`:

```powershell
pytest -v
# Or using Python's built-in unittest runner:
python -m unittest discover -s tests -v
```

### Manual API Testing via Swagger UI

1. Start the backend:
   ```powershell
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
2. Open `http://127.0.0.1:8000/docs` in your browser.
3. Expand **`GET /health`** and **`GET /models`** -> click **Try it out** -> **Execute**.
4. Expand **`POST /chat`** -> test with `{"message": "Explain machine learning", "stream": false}` first, then repeat the exact same request to observe `"cached": true`, and finally test `"stream": true`.
5. Expand **`POST /extract`** -> test with `{"text": "Rahul paid 500 rupees on 3 Dec."}` to verify structured JSON output.

## 10. Docker Instructions

From `llm-service/backend`:

```powershell
docker build -t llm-service-backend .
docker run --rm -p 8000:8000 --env-file .env llm-service-backend
```

Verify with `http://127.0.0.1:8000/health`.

## 11. Render & Vercel Deployment Instructions

### Deploy Backend on Render

1. Push `llm-service/` to a GitHub repository.
2. On Render, click **New + -> Web Service** and connect the repository.
3. Configure:
   - **Root Directory**: `backend`
   - **Runtime**: Python 3 (or Docker using `backend/Dockerfile`)
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
4. Add Environment Variables in Render:
   - `APP_ENV=production`
   - `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`
   - `GEMINI_MODEL`, `GROQ_MODEL`, `NVIDIA_MODEL`
   - `CORS_ORIGINS=https://your-vercel-app.vercel.app` (update once Vercel deploys)

### Deploy Bonus Frontend on Vercel

1. On Vercel, click **Add New -> Project** and import the same GitHub repository.
2. Set **Root Directory** to `frontend` (Framework Preset: **Vite**).
3. Add Environment Variable:
   - `VITE_API_URL=https://your-render-service.onrender.com`
4. Deploy, copy your live `https://*.vercel.app` URL, and set `CORS_ORIGINS` in Render to that exact origin.

## 12. Model Latency Comparison

> **Important**: No latency values are fabricated in this repository. Once your API keys are configured in `backend/.env`, run the included benchmark script from `llm-service/backend` to measure all three providers with identical prompts (`temperature=0.2`, `max_tokens=128`) and paste the generated Markdown table below:
>
> ```powershell
> python scripts/benchmark_latency.py
> ```

| Provider | Model | Min (ms) | Avg (ms) | Max (ms) | Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Gemini | `gemini-2.5-flash` | _Run benchmark_ | _Run benchmark_ | _Run benchmark_ | Pending local run |
| Groq | `llama-3.3-70b-versatile` | _Run benchmark_ | _Run benchmark_ | _Run benchmark_ | Pending local run |
| NVIDIA | `meta/llama-3.1-8b-instruct` | _Run benchmark_ | _Run benchmark_ | _Run benchmark_ | Pending local run |
