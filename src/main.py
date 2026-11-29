from router import route_query
from llm_client import generate_response

def ask(query: str):
    tier = route_query(query)
    print(f"[Router] Selected tier: {tier}")
    
    answer = generate_response(query, tier)
    print(f"[Response]\n{answer}\n" + "-"*40)

if __name__ == "__main__":
    ask("What is the capital of France?")
    ask("Explain the difference between REST and GraphQL in 3 bullet points.")
