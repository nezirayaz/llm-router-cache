import time
from router import route_query
from llm_client import generate_response
from cache import SemanticCache
from metrics import MetricsTracker

cache = SemanticCache(threshold=0.80)
metrics = MetricsTracker()


def ask(query: str):
    start_time = time.time()

    # 1. Check semantic cache first
    cached_answer = cache.get(query)
    if cached_answer:
        metrics.record("cache")
        elapsed = time.time() - start_time
        print(f"[Cache HIT] Returned in {elapsed:.2f}s (0 LLM generation cost)")
        print(f"[Response]\n{cached_answer}\n" + "-" * 40)
        return

    # 2. Cache miss -> route and call LLM
    tier = route_query(query)
    metrics.record(tier)
    print(f"[Cache MISS] -> [Router] Selected tier: {tier}")

    answer = generate_response(query, tier)
    cache.set(query, answer)

    elapsed = time.time() - start_time
    print(f"[Response] (took {elapsed:.2f}s)\n{answer}\n" + "-" * 40)


if __name__ == "__main__":
    ask("What is the capital of France?")
    ask("Tell me the capital city of France.")
    ask("Explain the difference between REST and GraphQL in 3 bullet points.")
    ask("Compare REST and GraphQL in 3 short points.")

    metrics.print_summary()
