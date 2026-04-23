"""Kafka ingestion throughput benchmark.

Measures end-to-end latency from `producer.send` to the document being
queryable on a worker. Useful for Contribution 2.

Approach:
  1. Record the latest Stats().num_docs on all workers (baseline).
  2. Push N documents via Kafka producer.
  3. Poll Stats() until total_docs == baseline + N (all workers combined).
  4. Report wall-clock time and throughput.

Usage:
  python -m benchmarks.bench_ingestion --path data/wiki.jsonl --limit 10000 \
      --out results/ingestion.csv
"""
from __future__ import annotations
import argparse
import csv
import time
from pathlib import Path

from common.config import ClusterConfig
from common.logging_utils import get_logger
from proto import search_pb2
from coordinator.worker_pool import WorkerPool
from ingestion.batch_loader import iter_jsonl
from ingestion.producer import DocumentProducer

log = get_logger("bench_ingestion")


def total_indexed(pool: WorkerPool) -> int:
    responses = pool.broadcast("Stats", search_pb2.Empty(), timeout=10.0)
    return sum(r.num_docs for r in responses if r is not None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--config", default="cluster.yaml")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = ClusterConfig.load(args.config)
    pool = WorkerPool(cfg.workers)
    try:
        baseline = total_indexed(pool)
        log.info(f"Baseline indexed = {baseline}")

        producer = DocumentProducer(
            bootstrap=cfg.kafka_bootstrap,
            topic=cfg.kafka_topic,
            num_shards=len(cfg.workers),
        )
        sent = 0
        t0 = time.perf_counter()
        for doc in iter_jsonl(args.path):
            producer.send(doc)
            sent += 1
            if sent >= args.limit:
                break
        producer.flush()
        producer.close()
        send_done = time.perf_counter()

        target = baseline + sent
        while True:
            n = total_indexed(pool)
            if n >= target:
                break
            if time.perf_counter() - t0 > args.timeout:
                log.warning(f"Timeout! indexed={n}, target={target}")
                break
            time.sleep(args.poll_interval)
        done = time.perf_counter()
    finally:
        pool.close()

    result = {
        "num_docs": sent,
        "send_sec": send_done - t0,
        "end_to_end_sec": done - t0,
        "send_docs_per_sec": sent / (send_done - t0) if send_done > t0 else 0.0,
        "e2e_docs_per_sec": sent / (done - t0) if done > t0 else 0.0,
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
