# LLM Router & Semantic Cache

![CI](https://github.com/nezirayaz/llm-router-cache/actions/workflows/ci.yml/badge.svg)

A production-ready, framework-free LLM query router and Redis-backed semantic cache built with **Python**, **FastAPI**, **Redis**, and **Docker** to reduce inference latency and API costs.

## Architecture & Key Features
* **Two-Tier Query Routing:** Routes simple queries to a fast, low-cost model (`small` tier) and complex or lengthy queries to a higher-capability model (`large` tier).
* **Persistent Semantic Cache (Redis + TTL):** Embeds incoming queries and checks cosine similarity (default threshold: `0.80`) against cached vectors stored in Redis with a 24-hour TTL.
* **Real-Time Cost & Hit-Rate Metrics:** Exposes live cache hit rates, tier distribution, and estimated cost savings via `GET /metrics`.
* **Containerized & CI-Tested:** Includes health-gated Docker Compose orchestration, an offline `pytest` suite, and automated GitHub Actions CI.

## API Endpoints
* `POST /ask` — Accepts `{"query": "..."}` and returns the answer, source (`cache`, `small`, or `large`), and latency.
* `GET /metrics` — Returns total requests, cache hit rate, model tier usage, and estimated cost savings.
* `GET /docs` — Interactive Swagger UI.

## Quickstart (Local)

1. **Clone and set up environment:**
   ```bash
   git clone [https://github.com/nezirayaz/llm-router-cache.git](https://github.com/nezirayaz/llm-router-cache.git)
   cd llm-router-cache
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY inside .env
   ```

3. **Start Redis (macOS via Homebrew):**
   ```bash
   brew install redis
   brew services start redis
   ```

4. **Run the FastAPI server:**
   ```bash
   uvicorn api:app --app-dir src --reload
   ```
   Open `http://127.0.0.1:8000/docs` to test the API.

## Run with Docker Compose
```bash
docker compose up --build
```
The API will be available at `http://localhost:8000/docs`.

## Running Tests
Tests run completely offline using mocks (no external API calls or live Redis required):
```bash
pytest -v
```
