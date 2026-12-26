import logging
import os
import time

import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cache import RedisSemanticCache
from llm_client import LLMTimeoutError, generate_response
from metrics import MetricsTracker
from router import route_query

logger = logging.getLogger(__name__)

app = FastAPI(
    title="LLM Router & Semantic Cache API",
    description="Routes queries between small/large LLMs with a semantic caching layer.",
    version="2.0.0",
)

cache = RedisSemanticCache(
    threshold=0.80,
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    ttl_seconds=86400,
)
metrics = MetricsTracker()


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    source: str
    latency_seconds: float


@app.post("/ask", response_model=QueryResponse)
def ask_llm(request: QueryRequest) -> QueryResponse:
    start_time = time.time()

    try:
        cached_answer = cache.get(request.query)
    except (redis.RedisError, OSError) as exc:
        logger.warning("Cache lookup failed; falling back to LLM: %s", exc)
        cached_answer = None

    if cached_answer is not None:
        metrics.record("cache")
        return QueryResponse(
            answer=cached_answer,
            source="cache",
            latency_seconds=round(time.time() - start_time, 4),
        )

    tier = route_query(request.query)

    try:
        answer = generate_response(request.query, tier)
    except (LLMTimeoutError, TimeoutError) as exc:
        logger.error("LLM generation timed out for tier '%s': %s", tier, exc)
        raise HTTPException(
            status_code=504,
            detail="LLM request timed out. Please try again.",
        ) from exc

    metrics.record(tier)

    try:
        cache.set(request.query, answer)
    except (redis.RedisError, OSError, TimeoutError) as exc:
        logger.warning("Cache write failed; returning response without caching: %s", exc)

    return QueryResponse(
        answer=answer,
        source=tier,
        latency_seconds=round(time.time() - start_time, 4),
    )


@app.get("/metrics")
def get_metrics() -> dict:
    return metrics.get_summary()
