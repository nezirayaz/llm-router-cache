import redis

import cache as cache_module
from cache import RedisSemanticCache, SemanticCache


def test_semantic_cache_hit_and_miss(monkeypatch):
    fake_vectors = {
        "capital of france": [1.0, 0.0],
        "france capital city": [0.95, 0.31],  # cosine similarity ~0.95 (>= 0.80)
        "what is graphql": [0.0, 1.0],        # cosine similarity 0.0 (< 0.80)
    }
    monkeypatch.setattr(cache_module, "get_embedding", lambda q: fake_vectors[q])

    cache = SemanticCache(threshold=0.80)
    assert cache.get("capital of france") is None

    cache.set("capital of france", "Paris")
    assert cache.get("france capital city") == "Paris"
    assert cache.get("what is graphql") is None


def test_redis_semantic_cache_graceful_fallback_on_redis_error(monkeypatch):
    class FailingRedisClient:
        def scan_iter(self, match=None):
            raise redis.ConnectionError("Redis connection refused")

        def set(self, key, value, ex=None):
            raise redis.ConnectionError("Redis connection refused")

    monkeypatch.setattr(cache_module, "get_embedding", lambda q: [1.0, 0.0])

    cache = RedisSemanticCache(threshold=0.80)
    cache.client = FailingRedisClient()

    assert cache.get("capital of france") is None
    cache.set("capital of france", "Paris")  # Should not raise
