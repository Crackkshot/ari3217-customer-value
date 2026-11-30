from prometheus_client import Counter, Histogram

REQUESTS = Counter(
    "prediction_requests_total",
    "Number of prediction requests",
    ["status"]
)

LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction request processing latency",
    buckets=(
        0.001, 0.0025, 0.005, 0.01,
        0.025, 0.05, 0.1, 0.25,
        0.5, 1, 2.5, 5
    )
)

RECENCY = Histogram(
    "prediction_input_recency_days",
    "Days since customer's last purchase",
    buckets=(7, 14, 30, 60, 90, 180, 365)
)

ERRORS = Counter(
    "prediction_errors_total",
    "Failed prediction requests",
    ["reason"]
)

ITEMS = Histogram(
    "prediction_items_returned",
    "Number of recommended products",
    buckets=(0, 1, 3, 5, 10, 20)
)
