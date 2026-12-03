# LLM Router & Semantic Cache

A lightweight Python implementation of an **LLM Query Router** and **Semantic Cache** designed to reduce LLM latency and API costs without sacrificing response quality. It exposes the router as a FastAPI service.

## How It Works
1. **Semantic Cache:** Converts incoming queries into vector embeddings (`gemini-embedding-001`) and computes cosine similarity against cached queries stored in Redis. If similarity exceeds the threshold (`0.80`), the cached response is returned immediately. Entries expire after 24 hours.
2. **Rule-Based Router:** On a cache miss, evaluates query length and complexity keywords to route simple queries to a fast/cheap model (`gemini-3.5-flash-lite`) and complex queries to a more capable model (`gemini-2.5-flash`).
3. **Metrics Tracker:** Logs cache hit rates, model distribution, and estimated cost savings against an all-large model baseline.

## Setup & Usage
```bash
git clone [https://github.com/nezirayaz/llm-router-cache.git](https://github.com/nezirayaz/llm-router-cache.git)
cd llm-router-cache
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the API
Install and start Redis with Homebrew, then confirm it responds with `PONG`:
```bash
brew install redis
brew services start redis
redis-cli ping
```

Set `GEMINI_API_KEY` in `.env`, then start the development server:
```bash
uvicorn api:app --app-dir src --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try `POST /ask` and view `GET /metrics`.

## Run with Docker Compose
```bash
docker compose up --build
```

The API will be available at [http://localhost:8000/docs](http://localhost:8000/docs).
