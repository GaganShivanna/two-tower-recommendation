from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

REQUEST_COUNT = Counter(
    "recsys_requests_total",
    "Total recommendation requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "recsys_request_latency_seconds",
    "Request latency",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
CACHE_HITS = Counter("recsys_cache_hits_total", "Cache hits", ["cache_type"])
FALLBACK_COUNT = Counter("recsys_fallback_total", "Fallback recommendations served")


def metrics_response() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
