"""Batch document loader.

Two modes:
  --mode kafka : publishes to Kafka (demonstrates the streaming path even
                 for bulk loads — this is what you want for benchmarks
                 that measure end-to-end ingestion throughput).
  --mode grpc  : calls IndexBatch on each worker directly, routed by
                 shard_for(doc_id). Faster for seeding; bypasses Kafka.

Accepts JSONL where each line is a Document
({"doc_id": ..., "text": ..., "title": ...}).
"""
from __future__ import annotations
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from common.config import ClusterConfig
from common.schemas import Document
from common.hashing import shard_for
from common.logging_utils import get_logger
from proto import search_pb2
from coordinator.worker_pool import WorkerPool
from ingestion.producer import DocumentProducer

log = get_logger("batch_loader")


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield Document.model_validate_json(line)
            except Exception as e:
                log.warning(f"skipping bad line: {e}")


def load_via_kafka(cfg: ClusterConfig, path: Path, limit: int | None = None) -> int:
    producer = DocumentProducer(
        bootstrap=cfg.kafka_bootstrap,
        topic=cfg.kafka_topic,
        num_shards=len(cfg.workers),
    )
    n = 0
    try:
        for doc in tqdm(iter_jsonl(path), desc="kafka", unit="doc"):
            producer.send(doc)
            n += 1
            if limit and n >= limit:
                break
        producer.flush()
    finally:
        producer.close()
    return n


def load_via_grpc(
    cfg: ClusterConfig, path: Path, limit: int | None = None, batch_size: int = 500
) -> int:
    pool = WorkerPool(cfg.workers)
    num_shards = len(cfg.workers)
    buckets: Dict[int, List[search_pb2.IndexRequest]] = defaultdict(list)
    total = 0

    def flush_bucket(sid: int) -> None:
        if not buckets[sid]:
            return
        batch = search_pb2.IndexBatchRequest(docs=buckets[sid])
        try:
            pool.stub(sid).IndexBatch(batch, timeout=120.0)
        except Exception as e:
            log.error(f"IndexBatch to shard {sid} failed: {e}")
        buckets[sid] = []

    try:
        for doc in tqdm(iter_jsonl(path), desc="grpc", unit="doc"):
            sid = shard_for(doc.doc_id, num_shards)
            buckets[sid].append(search_pb2.IndexRequest(doc_id=doc.doc_id, text=doc.text))
            if len(buckets[sid]) >= batch_size:
                flush_bucket(sid)
            total += 1
            if limit and total >= limit:
                break
        for sid in list(buckets.keys()):
            flush_bucket(sid)
    finally:
        pool.close()
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="JSONL corpus file")
    parser.add_argument("--mode", choices=["kafka", "grpc"], default="kafka")
    parser.add_argument("--config", default="cluster.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    cfg = ClusterConfig.load(args.config)
    path = Path(args.path)
    t0 = time.perf_counter()
    if args.mode == "kafka":
        n = load_via_kafka(cfg, path, args.limit)
    else:
        n = load_via_grpc(cfg, path, args.limit, args.batch_size)
    dt = time.perf_counter() - t0
    log.info(f"Loaded {n} docs in {dt:.1f}s ({n/dt:.0f} docs/s) via {args.mode}")


if __name__ == "__main__":
    main()
