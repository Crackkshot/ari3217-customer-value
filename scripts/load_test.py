import json
import random
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd

BASE_URL = "http://localhost:8000"
WORKERS = 5
DURATION = 120
INTERVAL = 1.0
SEED = 3217

customers = pd.read_parquet(
    "artifacts/batch_input.parquet",
    columns=["customer"]
).customer.astype(str).tolist()


def worker(worker_id):
    rng = random.Random(SEED + worker_id)
    results = []

    deadline = time.perf_counter() + DURATION

    while time.perf_counter() < deadline:
        start = time.perf_counter()
        customer = rng.choice(customers)

        try:
            with urlopen(
                f"{BASE_URL}/recommendations/{customer}",
                timeout=10
            ) as response:
                data = json.loads(response.read())

                status = response.status

                if not data["recommendations"]:
                    status = "empty"

        except HTTPError as exc:
            status = exc.code

        except Exception:
            status = "connection_error"

        elapsed = time.perf_counter() - start

        results.append({
            "status": status,
            "latency_ms": elapsed * 1000
        })

        time.sleep(max(0, INTERVAL - elapsed))

    return results


start = time.perf_counter()

print("Starting load test")
print("Concurrent workers:", WORKERS)
print("Duration:", DURATION, "seconds")
print("Target request rate:", WORKERS / INTERVAL)
print("Please wait approximately two minutes...")

with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    batches = list(pool.map(worker, range(WORKERS)))

results = [
    result
    for batch in batches
    for result in batch
]

elapsed = time.perf_counter() - start

successful = [
    result["latency_ms"]
    for result in results
    if result["status"] == 200
]

counts = Counter(
    str(result["status"])
    for result in results
)

summary = {
    "workers": WORKERS,
    "duration_seconds": elapsed,
    "total_requests": len(results),
    "successful_requests": len(successful),
    "failed_requests": len(results) - len(successful),
    "status_counts": dict(counts),
    "requests_per_second": len(results) / elapsed
}

if successful:
    summary.update({
        "mean_latency_ms": float(np.mean(successful)),
        "p50_latency_ms": float(np.percentile(successful, 50)),
        "p95_latency_ms": float(np.percentile(successful, 95)),
        "p99_latency_ms": float(np.percentile(successful, 99)),
        "max_latency_ms": float(np.max(successful))
    })

print(json.dumps(summary, indent=2))

Path("evidence/load_test.json").write_text(
    json.dumps(summary, indent=2)
)

pd.DataFrame(results).to_csv(
    "evidence/load_test_requests.csv",
    index=False
)
