"""Streaming producer that paces document publishing at a target rate.

Useful for the live demo and for stressing the streaming path.

Example: `python -m ingestion.streaming_producer --path data/wiki.jsonl --rate 500`
"""
from __future__ import annotations
import argparse
import time

from common.config import ClusterConfig
from common.logging_utils import get_logger
from ingestion.batch_loader import iter_jsonl
from ingestion.producer import DocumentProducer

log = get_logger("streaming_producer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--rate", type=float, default=100.0, help="docs/sec")
    parser.add_argument("--config", default="cluster.yaml")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = ClusterConfig.load(args.config)
    producer = DocumentProducer(
        bootstrap=cfg.kafka_bootstrap,
        topic=cfg.kafka_topic,
        num_shards=len(cfg.workers),
    )
    interval = 1.0 / args.rate
    n = 0
    t0 = time.perf_counter()
    try:
        next_send = time.perf_counter()
        for doc in iter_jsonl(args.path):
            now = time.perf_counter()
            if now < next_send:
                time.sleep(next_send - now)
            producer.send(doc)
            n += 1
            next_send += interval
            if args.limit and n >= args.limit:
                break
            if n % 1000 == 0:
                elapsed = time.perf_counter() - t0
                log.info(f"sent {n} in {elapsed:.1f}s ({n/elapsed:.0f} docs/s)")
        producer.flush()
    finally:
        producer.close()
    dt = time.perf_counter() - t0
    log.info(f"Done. Sent {n} docs in {dt:.1f}s (target {args.rate} d/s, actual {n/dt:.0f} d/s)")


if __name__ == "__main__":
    main()
