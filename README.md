# LLM Router & Semantic Cache

A lightweight, framework-free Python implementation of an **LLM Query Router** and **Semantic Cache** designed to reduce LLM latency and API costs without sacrificing response quality.

## How It Works
1. **Semantic Cache:** Converts incoming queries into vector embeddings (`gemini-embedding-001`) and computes cosine similarity against cached queries. If similarity exceeds the threshold (`0.80`), the cached response is returned immediately.
2. **Rule-Based Router:** On a cache miss, evaluates query length and complexity keywords to route simple queries to a fast/cheap model (`gemini-3.5-flash-lite`) and complex queries to a more capable model (`gemini-2.5-flash`).
3. **Metrics Tracker:** Logs cache hit rates, model distribution, and estimated cost savings against an all-large model baseline.

## Setup & Usage
```bash
git clone [https://github.com/nezirayaz/llm-router-cache.git](https://github.com/nezirayaz/llm-router-cache.git)
cd llm-router-cache
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
