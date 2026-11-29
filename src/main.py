import time
from router import route_query
from llm_client import generate_response
from cache import ExactCache

cache = ExactCache()


def ask(query: str):
    start_time = time.time()

    # 1. Check cache first
    cached_answer = cache.get(query)
    if cached_answer:
        elapsed = time.time() - start_time
        print(f"[Cache HIT] Returned in {elapsed:.4f}s (0 LLM cost)")
        print(f"[Response]\n{cached_answer}\n" + "-" * 40)
        return

    # 2. Cache miss -> route and call LLM
    tier = route_query(query)
    print(f"[Cache MISS] -> [Router] Selected tier: {tier}")

    answer = generate_response(query, tier)
    cache.set(query, answer)

    elapsed = time.time() - start_time
    print(f"[Response] (took {elapsed:.2f}s)\n{answer}\n" + "-" * 40)


if __name__ == "__main__":
    ask("What is the capital of France?")
    ask("what is the capital of france?  ")  # Should hit cache!
    ask("Explain the difference between REST and GraphQL in 3 bullet points.")
