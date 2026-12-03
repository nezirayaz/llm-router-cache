class MetricsTracker:
    """
    Tracks router decisions, cache hit rates, and estimated cost savings
    compared to routing all queries to the large model.
    """

    # Relative cost units per request (illustrative baseline)
    COST_UNITS = {
        "large": 10.0,
        "small": 1.0,
        "cache": 0.0
    }

    def __init__(self):
        self.total_requests = 0
        self.cache_hits = 0
        self.small_calls = 0
        self.large_calls = 0

    def record(self, source: str) -> None:
        """Records a request outcome: 'cache', 'small', or 'large'."""
        self.total_requests += 1
        if source == "cache":
            self.cache_hits += 1
        elif source == "small":
            self.small_calls += 1
        elif source == "large":
            self.large_calls += 1

    def get_summary(self) -> dict:
        if self.total_requests == 0:
            return {
                "total_requests": 0,
                "cache_hits": 0,
                "hit_rate_percent": 0.0,
                "small_model_calls": 0,
                "large_model_calls": 0,
                "estimated_cost_savings_percent": 0.0,
            }

        hit_rate = (self.cache_hits / self.total_requests) * 100
        baseline_cost = self.total_requests * self.COST_UNITS["large"]
        actual_cost = (
            self.large_calls * self.COST_UNITS["large"]
            + self.small_calls * self.COST_UNITS["small"]
        )
        cost_savings = ((baseline_cost - actual_cost) / baseline_cost) * 100

        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "hit_rate_percent": round(hit_rate, 1),
            "small_model_calls": self.small_calls,
            "large_model_calls": self.large_calls,
            "estimated_cost_savings_percent": round(cost_savings, 1),
        }

    def print_summary(self) -> None:
        if self.total_requests == 0:
            print("No requests recorded.")
            return

        hit_rate = (self.cache_hits / self.total_requests) * 100
        baseline_cost = self.total_requests * self.COST_UNITS["large"]
        actual_cost = (
            self.large_calls * self.COST_UNITS["large"]
            + self.small_calls * self.COST_UNITS["small"]
        )
        cost_savings = ((baseline_cost - actual_cost) / baseline_cost) * 100

        print("\n" + "=" * 40)
        print("SYSTEM METRICS SUMMARY")
        print("=" * 40)
        print(f"Total Requests   : {self.total_requests}")
        print(f"Cache Hits       : {self.cache_hits} ({hit_rate:.1f}%)")
        print(f"Small Model Calls: {self.small_calls}")
        print(f"Large Model Calls: {self.large_calls}")
        print(f"Est. Cost Savings: {cost_savings:.1f}% (vs. all-large baseline)")
        print("=" * 40)
