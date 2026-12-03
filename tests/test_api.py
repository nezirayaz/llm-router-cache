from fastapi.testclient import TestClient

import api
import cache as cache_module
from cache import SemanticCache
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
