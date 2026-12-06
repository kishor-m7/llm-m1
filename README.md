# Multi-Provider LLM Service 

A production-style, modular **LLM Gateway** built with FastAPI and Python 3.12 that gives multiple client applications a unified interface to Google Gemini, Groq, and NVIDIA NIM with automatic fallback routing, Server-Sent Events (SSE) streaming, Pydantic-validated structured extraction, and TTL response caching.

## Project Overview

Instead of coupling every application directly to a single AI vendor SDK, this service centralizes LLM communication behind a reusable REST and SSE gateway:

- **Primary Provider**: Google Gemini (`gemini-2.5-flash`)
- **First Fallback**: Groq (`llama-3.3-70b-versatile`)
- **Second Fallback**: NVIDIA NIM (`meta/llama-3.1-8b-instruct`)

If Gemini fails (timeout, rate limit, auth error, or outage), the router automatically falls back to Groq, and if Groq fails, to NVIDIA—while redacting API keys from all logs and error payloads.

##  Architecture Diagram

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

##  Features

- **Streaming & Non-Streaming Chat (`POST /chat`)**: Incremental token streaming via Server-Sent Events (`metadata`, `chunk`, `done`, `error`) plus a synchronous JSON mode for testing.
- **Structured Information Extraction (`POST /extract`)**: Converts unstructured text into Pydantic-validated JSON (`name`, `amount`, `date`), strips accidental markdown code fences, tracks `missing_fields`, and rejects unstructured prose.
- **Centralized Fallback Routing**: Sequential `Gemini -> Groq -> NVIDIA` execution with timeout handling, rate-limit classification, provider attribution, and secret redaction.
- **Normalized TTL Response Cache**: SHA-256 keyed in-memory LRU/TTL cache with hit/miss tracking; never caches failed responses or incomplete streams.
- **Operational Endpoints**: `GET /health` for Render health checks and cache stats, and `GET /models` for non-sensitive provider availability.
- **Bonus Frontend Dashboard**: React + Vite + Tailwind CSS LLM Control Center with Render cold-start wake-up indicator, streaming playground, extraction tester, and live provider/latency telemetry.

##  Technology Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic, HTTPX, `python-dotenv`
- **AI Providers**: `google-genai` (Google Gemini), `groq` (Groq API), HTTPX OpenAI-compatible client (NVIDIA NIM)
- **Testing**: `pytest`, `pytest-asyncio`, Python `unittest`, FastAPI `TestClient`
- **Deployment**: Docker, Render (backend), Vercel (frontend)
- **Frontend (Bonus)**: React 18, Vite 5, Tailwind CSS 3

##  Project Folder Structure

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


