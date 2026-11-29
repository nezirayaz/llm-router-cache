# Keywords that typically indicate a complex task requiring a larger model
COMPLEX_KEYWORDS = [
    "analyze", "compare", "code", "contract",
    "summarize", "architecture", "explain"
]

def route_query(query: str) -> str:
    """
    Routes a user query to either a 'small' (cheap/fast) or 'large' (capable) LLM
    based on length and complexity keywords.
    """
    # Normalize the query to lowercase for case-insensitive matching
    query_lower = query.lower()

    # Route long, detailed queries directly to the large model
    if len(query_lower.split()) > 15:
        return "large"

    # Check if any complex keyword exists in the query
    for keyword in COMPLEX_KEYWORDS:
        if keyword in query_lower:
            return "large"

    # Default to the small model for simple, short queries
    return "small"


if __name__ == "__main__":
    test_queries = [
        "How much is this?",
        "Please analyze this rental contract and list the legal risks.",
        "When will my package arrive?",
        "Can you explain how to build an asynchronous data pipeline using Python and FastAPI in detail?"
    ]

    for q in test_queries:
        print(f"Query: {q}\n  -> Model: {route_query(q)}\n")


