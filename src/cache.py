import json
import logging
import uuid
from typing import Optional

import numpy as np
import redis

from llm_client import get_embedding

logger = logging.getLogger(__name__)


class ExactCache:
    """
    A simple in-memory exact-match cache for LLM responses.
    Normalizes queries (lowercase and stripped) before lookup.
    """

    def __init__(self):
        self._store: dict[str, str] = {}

    def _normalize(self, query: str) -> str:
        return query.strip().lower()

    def get(self, query: str) -> Optional[str]:
        key = self._normalize(query)
        return self._store.get(key)

    def set(self, query: str, response: str) -> None:
        key = self._normalize(query)
        self._store[key] = response


class SemanticCache:
    """
    An in-memory semantic cache using embeddings and cosine similarity.
    Returns a cached response if a semantically similar query exists above the threshold.
    """

    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        # Stores tuples of (embedding_vector, response_text)
        self._entries: list[tuple[np.ndarray, str]] = []

    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        dot_product = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot_product / (norm_a * norm_b))

    def get(self, query: str) -> Optional[str]:
        if not self._entries:
            return None

        query_vec = np.array(get_embedding(query))
        best_score = -1.0
        best_response = None

        for cached_vec, response in self._entries:
            score = self._cosine_similarity(query_vec, cached_vec)
            if score > best_score:
                best_score = score
                best_response = response
        print(f"[SemanticCache] Best similarity score: {best_score:.4f}")

        if best_score >= self.threshold:
            print(f"[SemanticCache] Match found! Similarity: {best_score:.2f}")
            return best_response

        return None

    def set(self, query: str, response: str) -> None:
        query_vec = np.array(get_embedding(query))
        self._entries.append((query_vec, response))


class RedisSemanticCache:
    """
    Persistent semantic cache backed by Redis with TTL support.
    """

    def __init__(
        self,
        threshold: float = 0.80,
        host: str = "localhost",
        port: int = 6379,
        ttl_seconds: int = 86400,
        socket_connect_timeout: float = 2.0,
        socket_timeout: float = 2.0,
    ):
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.prefix = "semcache:"
        self.client = redis.Redis(
            host=host,
            port=port,
            decode_responses=True,
            socket_connect_timeout=socket_connect_timeout,
            socket_timeout=socket_timeout,
        )

    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        dot_product = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot_product / (norm_a * norm_b))

    def get(self, query: str) -> Optional[str]:
        try:
            keys = list(self.client.scan_iter(match=f"{self.prefix}*"))
        except (redis.RedisError, OSError) as exc:
            logger.warning(
                "Redis unavailable during cache lookup; falling back to LLM: %s",
                exc,
            )
            return None

        if not keys:
            return None

        try:
            query_vec = np.array(get_embedding(query))
        except TimeoutError as exc:
            logger.warning(
                "Embedding timed out during cache lookup; falling back to LLM: %s",
                exc,
            )
            return None

        best_score = -1.0
        best_response = None

        for key in keys:
            try:
                raw = self.client.get(key)
            except (redis.RedisError, OSError) as exc:
                logger.warning(
                    "Redis connection lost while reading cache; falling back to LLM: %s",
                    exc,
                )
                return None

            if not raw:
                continue
            entry = json.loads(raw)
            cached_vec = np.array(entry["embedding"])
            score = self._cosine_similarity(query_vec, cached_vec)
            if score > best_score:
                best_score = score
                best_response = entry["response"]

        print(f"[RedisSemanticCache] Best similarity score: {best_score:.4f}")
        if best_score >= self.threshold:
            print(f"[RedisSemanticCache] Match found! Similarity: {best_score:.2f}")
            return best_response

        return None

    def set(self, query: str, response: str) -> None:
        try:
            query_vec = get_embedding(query)
            payload = json.dumps({
                "query": query,
                "embedding": query_vec,
                "response": response,
            })
            key = f"{self.prefix}{uuid.uuid4().hex}"
            self.client.set(key, payload, ex=self.ttl_seconds)
        except (redis.RedisError, OSError, TimeoutError) as exc:
            logger.warning(
                "Cache write skipped due to Redis/embedding error: %s",
                exc,
            )
