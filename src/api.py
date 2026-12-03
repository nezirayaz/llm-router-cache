import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

from cache import RedisSemanticCache
from llm_client import generate_response
from metrics import MetricsTracker
from router import route_query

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

    cached_answer = cache.get(request.query)
    if cached_answer is not None:
        metrics.record("cache")
        return QueryResponse(
            answer=cached_answer,
            source="cache",
            latency_seconds=round(time.time() - start_time, 4),
        )

    tier = route_query(request.query)
    metrics.record(tier)

    answer = generate_response(request.query, tier)
    cache.set(request.query, answer)

    return QueryResponse(
        answer=answer,
        source=tier,
        latency_seconds=round(time.time() - start_time, 4),
    )


@app.get("/metrics")
def get_metrics() -> dict:
    return metrics.get_summary()
