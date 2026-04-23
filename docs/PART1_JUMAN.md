# Part 1 — Distributed Index & Coordinator (Juman)

## What you own
- `proto/search.proto` — the gRPC contract (shared but you are the locker)
- `worker/inverted_index.py` — per-shard inverted index data structure
- `worker/server.py` — worker gRPC server (IndexDocument, IndexBatch, KeywordSearch, Stats, Flush methods)
- `coordinator/` — everything
  - `worker_pool.py` — parallel gRPC fan-out
  - `merge.py` — top-k merge across shards
  - `query_router.py` — query broadcast + result merging
  - `rest_api.py` — FastAPI endpoints
  - `server.py` — entry point

## What you depend on from others
- Nothing hard-blocking. Vector methods on the worker are stubbed by Veda's code;
  if Veda is behind, your coordinator still serves `/search/keyword` and `/stats`.

## How to verify your part works
```bash
# 1. Unit tests
pytest tests/test_inverted_index.py tests/test_merge.py tests/test_tokenize.py -v

# 2. Local 3-worker smoke test (bypasses Kafka)
bash scripts/smoke_test.sh
```

## Benchmark for the report
```bash
# Run on 1, 2, 3, 4 workers — edit cluster.yaml between runs
python -m benchmarks.bench_indexing --path data/wiki.jsonl --limit 100000 \
    --out results/index_1worker.csv
```

The claim to support is **near-linear speedup**: 2x workers → ~2x docs/sec, up to network/coordinator limits.
