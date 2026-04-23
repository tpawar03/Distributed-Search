# Distributed Search System with Streaming Ingestion and Vector Similarity

ENGR-E516 Engineering Cloud Computing — Spring 2026
Juman Manoj Kumar Das, Tanmay Pawar, Veda Abhishek Kovvireddy

## Architecture

```
                 ┌──────────────────────┐
   Clients ────▶ │   Coordinator (VM0)  │ ◀─── REST API (FastAPI)
                 │  - query router      │
                 │  - shard merger      │
                 │  - global IDF        │
                 └──────────┬───────────┘
                            │ gRPC
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
      Worker 0           Worker 1          Worker 2
      (VM1)              (VM2)             (VM3)
      - inv. index       - inv. index      - inv. index
      - FAISS index      - FAISS index     - FAISS index
      - Kafka consumer   - Kafka consumer  - Kafka consumer
          ▲                 ▲                 ▲
          └─────────────────┼─────────────────┘
                            │
                     ┌──────┴──────┐
                     │  Kafka      │ (on VM0 or dedicated)
                     │  broker     │
                     └──────┬──────┘
                            │
                     Producers (batch / streaming)
```

## Parallel Work Division

| Part | Owner | Modules | Dependencies on others |
|------|-------|---------|------------------------|
| **Part 1 — Distributed Index & Coordinator** | Juman | `coordinator/`, `worker/inverted_index.py`, `worker/server.py`, `proto/` | Locks gRPC contract first |
| **Part 2 — Streaming Ingestion** | Tanmay | `ingestion/`, `worker/kafka_consumer.py`, Kafka deployment | Uses gRPC client to worker |
| **Part 3 — Vector Search & Benchmarks** | Veda | `vectorizer/`, `worker/vector_index.py`, `benchmarks/` | Uses coordinator for global IDF |

All three leads share: `common/` (schemas, tokenizer, config, hashing) and `proto/search.proto`.

## Work Order (Weeks)

**Week 1 — TOGETHER.** Lock `proto/search.proto` + `common/schemas.py`. Provision 4 Jetstream2 VMs. Test SSH, Python 3.10, shared NFS mount. After this, the three parts decouple.

**Weeks 2–6 — PARALLEL.**
- Juman builds coordinator + inverted index + merge logic. Exposes working gRPC endpoints with stub vector responses.
- Tanmay deploys Kafka, builds producer + consumer. Calls worker's `IndexDocument` gRPC.
- Veda builds TF-IDF + FAISS inside `worker/vector_index.py`. Builds benchmarks against coordinator.

**Week 7 — Integration & Benchmarking** (all three).
**Week 8 — Report & Demo** (all three).

## Setup

```bash
# On each VM
sudo apt update && sudo apt install -y python3.10 python3.10-venv build-essential
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate gRPC Python stubs (run once, commit the generated files)
bash scripts/gen_proto.sh
```

## Running the System

```bash
# On VM0 (coordinator)
bash scripts/run_coordinator.sh

# On each worker VM (VM1, VM2, VM3)
SHARD_ID=0 bash scripts/run_worker.sh   # change SHARD_ID per worker

# Start Kafka (on VM0 or dedicated VM)
docker compose -f scripts/docker-compose.kafka.yml up -d

# Ingest a batch
python -m ingestion.batch_loader --path data/wiki_sample.jsonl --mode kafka

# Query
curl 'http://vm0:8000/search/keyword?q=distributed+systems&k=10'
curl -X POST 'http://vm0:8000/search/vector' -d '{"q":"cloud computing","k":10}'
```

See `docs/` and the section READMEs for each part.
