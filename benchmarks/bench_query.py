"""Query latency benchmark.

Hits the coordinator's REST API with a list of queries and measures p50/p95/p99
latency for both keyword and vector search paths.

Usage:
  python -m benchmarks.bench_query \
      --queries benchmarks/queries.txt \
      --url http://vm0:8000 \
      --mode keyword \
      --out results/query_keyword.csv
"""
from __future__ import annotations
import argparse
import csv
import statistics
import time
from pathlib import Path

import httpx

from common.logging_utils import get_logger

log = get_logger("bench_query")


def load_queries(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def run(url: str, queries: list[str], mode: str, k: int, warmup: int = 5) -> list[float]:
    client = httpx.Client(timeout=30.0)
    # Warmup
    for q in queries[:warmup]:
        _hit(client, url, mode, q, k)
    latencies = []
    for q in queries:
        t0 = time.perf_counter()
        _hit(client, url, mode, q, k)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    client.close()
    return latencies


def _hit(client: httpx.Client, url: str, mode: str, q: str, k: int) -> None:
    if mode == "keyword":
        r = client.get(f"{url}/search/keyword", params={"q": q, "k": k})
    else:
        r = client.post(f"{url}/search/vector", json={"q": q, "k": k})
    r.raise_for_status()


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return statistics.quantiles(values, n=100)[int(p) - 1] if len(values) > 1 else values[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--mode", choices=["keyword", "vector"], default="keyword")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    queries = load_queries(Path(args.queries))
    log.info(f"Loaded {len(queries)} queries")

    all_latencies: list[float] = []
    for r in range(args.repeats):
        lats = run(args.url, queries, args.mode, args.k)
        all_latencies.extend(lats)
        log.info(f"rep {r+1}: n={len(lats)} mean={statistics.mean(lats):.1f}ms")

    result = {
        "mode": args.mode,
        "k": args.k,
        "n": len(all_latencies),
        "mean_ms": statistics.mean(all_latencies),
        "p50_ms": pct(all_latencies, 50),
        "p95_ms": pct(all_latencies, 95),
        "p99_ms": pct(all_latencies, 99),
        "max_ms": max(all_latencies),
    }
    log.info(f"Result: {result}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_header = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(result.keys()))
            if write_header:
                w.writeheader()
            w.writerow(result)


if __name__ == "__main__":
    main()
