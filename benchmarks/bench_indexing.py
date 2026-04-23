"""Indexing throughput benchmark.

Measures: time to index N documents as a function of cluster size.
This is the key Contribution 1 result — near-linear speedup claim.

Workflow:
  1. Reset workers (call Flush) — optional
  2. Stream a fixed-size corpus to workers via gRPC (bypasses Kafka so
     we isolate indexing speed from Kafka overhead)
  3. Record wall-clock time
  4. Print docs/sec and compare against single-worker baseline

Run with varying `--workers` (edit cluster.yaml between runs, or run on
different subsets of VMs). The output CSV can drive the speedup plot in
the report.

Usage:
  python -m benchmarks.bench_indexing --path data/wiki.jsonl --limit 100000 --out results/index.csv
"""
from __future__ import annotations
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

from common.config import ClusterConfig
from common.hashing import shard_for
from common.logging_utils import get_logger
from proto import search_pb2
from coordinator.worker_pool import WorkerPool
from ingestion.batch_loader import iter_jsonl

log = get_logger("bench_indexing")


def bench(cfg: ClusterConfig, path: Path, limit: int, batch_size: int) -> dict:
    pool = WorkerPool(cfg.workers)
    num_shards = len(cfg.workers)
    buckets = defaultdict(list)
    total = 0

    def flush(sid: int):
        if not buckets[sid]:
            return
        req = search_pb2.IndexBatchRequest(docs=buckets[sid])
        pool.stub(sid).IndexBatch(req, timeout=300.0)
        buckets[sid] = []

    t0 = time.perf_counter()
    try:
        for doc in iter_jsonl(path):
            sid = shard_for(doc.doc_id, num_shards)
            buckets[sid].append(search_pb2.IndexRequest(doc_id=doc.doc_id, text=doc.text))
            if len(buckets[sid]) >= batch_size:
                flush(sid)
            total += 1
            if total >= limit:
                break
        for sid in list(buckets.keys()):
            flush(sid)
    finally:
        pool.close()
    dt = time.perf_counter() - t0
    return {
        "num_workers": num_shards,
        "num_docs": total,
        "elapsed_sec": dt,
        "docs_per_sec": total / dt if dt > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--config", default="cluster.yaml")
    parser.add_argument("--out", default=None, help="Append result to this CSV")
    args = parser.parse_args()

    cfg = ClusterConfig.load(args.config)
    result = bench(cfg, Path(args.path), args.limit, args.batch_size)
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
