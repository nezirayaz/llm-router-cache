from typing import Optional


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
        """Returns the cached response if found, otherwise None."""
        key = self._normalize(query)
        return self._store.get(key)

    def set(self, query: str, response: str) -> None:
        """Stores a query-response pair in the cache."""
        key = self._normalize(query)
        self._store[key] = response
