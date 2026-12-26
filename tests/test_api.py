import redis
from fastapi.testclient import TestClient

import api
import cache as cache_module
from cache import RedisSemanticCache, SemanticCache
from llm_client import LLMTimeoutError
from metrics import MetricsTracker


def test_ask_and_metrics_endpoints(monkeypatch):
    monkeypatch.setattr(cache_module, "get_embedding", lambda q: [1.0, 0.0])
    monkeypatch.setattr(api, "generate_response", lambda q, tier: "Paris")
    monkeypatch.setattr(api, "cache", SemanticCache(threshold=0.80))
    monkeypatch.setattr(api, "metrics", MetricsTracker())

    client = TestClient(api.app)

    # First request -> cache miss, routed to small
    r1 = client.post("/ask", json={"query": "What is the capital of France?"})
    assert r1.status_code == 200
    assert r1.json()["source"] == "small"
    assert r1.json()["answer"] == "Paris"

    # Second similar request -> cache hit
    r2 = client.post("/ask", json={"query": "Tell me the capital city of France."})
    assert r2.status_code == 200
    assert r2.json()["source"] == "cache"
    assert r2.json()["answer"] == "Paris"

    # Metrics check
    m = client.get("/metrics")
    assert m.status_code == 200
    data = m.json()
    assert data["total_requests"] == 2
    assert data["cache_hits"] == 1
    assert data["small_model_calls"] == 1


def test_ask_falls_back_to_llm_when_redis_unavailable(monkeypatch):
    class FailingRedisClient:
        def scan_iter(self, match=None):
            raise redis.ConnectionError("Redis unavailable")

        def set(self, key, value, ex=None):
            raise redis.ConnectionError("Redis unavailable")

    failing_cache = RedisSemanticCache(threshold=0.80)
    failing_cache.client = FailingRedisClient()

    monkeypatch.setattr(cache_module, "get_embedding", lambda q: [1.0, 0.0])
    monkeypatch.setattr(api, "generate_response", lambda q, tier: "Paris")
    monkeypatch.setattr(api, "cache", failing_cache)
    monkeypatch.setattr(api, "metrics", MetricsTracker())

    client = TestClient(api.app)
    res = client.post("/ask", json={"query": "What is the capital of France?"})

    assert res.status_code == 200
    assert res.json()["source"] == "small"
    assert res.json()["answer"] == "Paris"

    metrics_data = client.get("/metrics").json()
    assert metrics_data["total_requests"] == 1
    assert metrics_data["cache_hits"] == 0
    assert metrics_data["small_model_calls"] == 1


def test_ask_returns_504_on_llm_timeout(monkeypatch):
    def slow_generate_response(query, tier):
        raise LLMTimeoutError("LLM generation timed out after 30s")

    monkeypatch.setattr(cache_module, "get_embedding", lambda q: [1.0, 0.0])
    monkeypatch.setattr(api, "generate_response", slow_generate_response)
    monkeypatch.setattr(api, "cache", SemanticCache(threshold=0.80))
    monkeypatch.setattr(api, "metrics", MetricsTracker())

    client = TestClient(api.app)
    res = client.post("/ask", json={"query": "What is the capital of France?"})

    assert res.status_code == 504
    assert "timed out" in res.json()["detail"].lower()
    assert client.get("/metrics").json()["total_requests"] == 0
