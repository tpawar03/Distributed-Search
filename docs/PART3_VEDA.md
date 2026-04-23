# Part 3 — Vector Search & Evaluation (Veda)

## What you own
- `vectorizer/tfidf.py` — standalone TF-IDF utility (for tests + benchmarks)
- `vectorizer/svd_reducer.py` — SVD wrapper
- `worker/vector_index.py` — per-shard FAISS index
- `coordinator/idf_coordinator.py` — the distributed IDF + SVD + broadcast pipeline
- Four RPC methods in `worker/server.py`: `GetDocumentFrequencies`, `SetGlobalIDF`, `BuildVectorIndex`, `VectorSearch`
- `benchmarks/` — all three benchmark scripts
- `benchmarks/queries.txt` — sample queries for latency benchmark

## What you depend on from others
- `InvertedIndex.iter_docs()` and `.document_frequencies()` from Juman. Already implemented.
- `proto/search.proto` locked Week 1 — all four of your RPCs are in the contract.
- Kafka-loaded corpus from Tanmay for the benchmark runs (but you can seed via gRPC for iteration).

## The two-pass algorithm (know this cold — it's the trickiest part)

```
   ┌─ Pass 1: aggregate DFs ─────────────────────────────┐
   │  Coordinator calls GetDocumentFrequencies on each   │
   │  worker in parallel, sums term->df maps, sums N.    │
   └─────────────────────────────────────────────────────┘
                          │
   ┌─ Pass 2: fit SVD ───────────────────────────────────┐
   │  Coordinator reads a sample corpus, builds sparse   │
   │  TF-IDF rows using GLOBAL idf, fits TruncatedSVD    │
   │  to produce `components_` matrix (dim, vocab_size). │
   └─────────────────────────────────────────────────────┘
                          │
   ┌─ Broadcast ─────────────────────────────────────────┐
   │  SetGlobalIDF (idf map + vocab order + SVD matrix)  │
   │  → every worker. Then BuildVectorIndex on each.     │
   │  Workers project local postings to dense vectors    │
   │  using the SAME matrix, insert into local FAISS.    │
   └─────────────────────────────────────────────────────┘
                          │
   ┌─ Query time ────────────────────────────────────────┐
   │  Coordinator tokenizes query, builds sparse TF-IDF, │
   │  projects with SVD matrix, L2-normalizes.           │
   │  Broadcasts dense vec to all shards via             │
   │  VectorSearch. Merges by cosine similarity.         │
   └─────────────────────────────────────────────────────┘
```

**Why this works:** Every worker projects with the same matrix. Same input → same dense vector. Inner product between query and docs = cosine similarity (because everything is L2-normalized). FAISS IndexHNSWFlat with METRIC_INNER_PRODUCT handles the ANN part.

## How to verify your part works

```bash
# Unit tests
pytest tests/test_vector_pipeline.py -v
# Smoke test — full pipeline end to end on a single machine
bash scripts/smoke_test.sh
# In the output look for "vector search" section — should return ranked docs
```

## Benchmarks for the report

```bash
# Query latency (run after cluster is loaded + vector index built)
python -m benchmarks.bench_query --queries benchmarks/queries.txt \
    --url http://coordinator:8000 --mode keyword \
    --out results/query_keyword.csv
python -m benchmarks.bench_query --queries benchmarks/queries.txt \
    --url http://coordinator:8000 --mode vector \
    --out results/query_vector.csv
```

## Tuning knobs to explore in the report

- **`dim`** — SVD output dimension. 128/256/512. Higher = better accuracy, slower.
- **`max_vocab`** — caps vocabulary size. 10k/50k/100k.
- **HNSW `efSearch`** — accuracy/speed tradeoff in `vector_index.py`. Currently 32.
- **Number of shards** — 1 vs 2 vs 3 workers, measure speedup.
- **Quality**: sample 20 queries, manually judge top-5 relevance (Precision@5). Compare keyword vs vector.
