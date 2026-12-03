from router import route_query


def test_simple_query_routes_to_small():
    assert route_query("What is the capital of France?") == "small"


def test_keyword_query_routes_to_large():
    assert route_query("Explain the difference between REST and GraphQL.") == "large"


def test_long_query_routes_to_large():
    long_query = " ".join(["word"] * 20)
    assert route_query(long_query) == "large"
