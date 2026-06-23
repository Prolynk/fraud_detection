"""Benchmark /predict latency to simulate production-grade performance.

Runs N requests against a locally running API and reports p50/p95/p99 + throughput.
"""
from __future__ import annotations

import argparse
import statistics
import time

import httpx


SAMPLE_TX = {
    "features": {
        "TransactionAmt": 125.50,
        "ProductCD": "W",
        "card4": "visa",
        "card6": "debit",
        "P_emaildomain": "gmail.com",
        "DeviceType": "desktop",
    }
}


def bench(url: str, n: int) -> None:
    with httpx.Client(base_url=url, timeout=10.0) as client:
        # warmup
        for _ in range(20):
            client.post("/predict", json=SAMPLE_TX)

        latencies = []
        t0 = time.perf_counter()
        for _ in range(n):
            r = client.post("/predict", json=SAMPLE_TX)
            r.raise_for_status()
            latencies.append(r.json()["latency_ms"])
        wall = time.perf_counter() - t0

    latencies.sort()
    p50 = latencies[int(0.50 * n)]
    p95 = latencies[int(0.95 * n)]
    p99 = latencies[int(0.99 * n)]
    print(f"Requests: {n}")
    print(f"Throughput: {n / wall:.1f} req/s")
    print(f"Server-side latency (ms)  mean={statistics.mean(latencies):.2f}  "
          f"p50={p50:.2f}  p95={p95:.2f}  p99={p99:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()
    bench(args.url, args.n)
