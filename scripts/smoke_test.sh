#!/usr/bin/env bash
# End-to-end smoke test — runs coordinator + 3 workers on a single host
# with Kafka disabled, seeds a tiny corpus via gRPC, runs a query.
#
# Use this to validate the code before deploying to Jetstream2.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

if [[ ! -f proto/search_pb2.py ]]; then
    bash scripts/gen_proto.sh
fi

# Write a local-only cluster config to a temp file
cat > /tmp/cluster.local.yaml <<EOF
coordinator_host: localhost
coordinator_grpc_port: 50050
coordinator_rest_port: 8000
kafka_bootstrap: localhost:9092
kafka_topic: documents
workers:
  - shard_id: 0
    host: localhost
    port: 50051
  - shard_id: 1
    host: localhost
    port: 50052
  - shard_id: 2
    host: localhost
    port: 50053
EOF

# Start 3 workers with Kafka disabled
for i in 0 1 2; do
    SHARD_ID=$i WORKER_PORT=$((50051 + i)) CLUSTER_CONFIG=/tmp/cluster.local.yaml \
        python -m worker.server --no-kafka \
        --shard-id $i --port $((50051 + i)) --config /tmp/cluster.local.yaml \
        > /tmp/worker_$i.log 2>&1 &
    echo "started worker $i (pid $!)"
done
sleep 3

# Start coordinator
CLUSTER_CONFIG=/tmp/cluster.local.yaml \
    python -m coordinator.server --config /tmp/cluster.local.yaml --port 8000 \
    > /tmp/coordinator.log 2>&1 &
COORD_PID=$!
echo "started coordinator (pid $COORD_PID)"

# Wait for coordinator to actually accept connections
echo "waiting for coordinator to be ready..."
for i in {1..40}; do
    if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
        echo "coordinator ready"
        break
    fi
    sleep 0.5
done

cleanup() {
    echo "cleaning up..."
    kill $(jobs -p) 2>/dev/null || true
    rm -f /tmp/smoke_corpus.jsonl /tmp/cluster.local.yaml
}
trap cleanup EXIT

# Generate a tiny corpus
python - <<'PY'
import json
docs = [
    ("d1", "Distributed systems coordinate work across many machines using consensus"),
    ("d2", "Cloud computing delivers on demand compute storage and networking"),
    ("d3", "Information retrieval builds inverted indexes from tokenized text"),
    ("d4", "Approximate nearest neighbor search finds similar vectors at scale"),
    ("d5", "Apache Kafka is a distributed log used for streaming ingestion"),
    ("d6", "MapReduce simplifies parallel data processing on large clusters"),
    ("d7", "TF-IDF weights terms by their frequency and rarity in a corpus"),
    ("d8", "FAISS provides billion scale similarity search with GPU support"),
    ("d9", "Kubernetes orchestrates containers across cloud virtual machines"),
    ("d10", "Vector embeddings encode semantic meaning in dense real-valued space"),
]
with open("/tmp/smoke_corpus.jsonl", "w") as f:
    for did, text in docs:
        f.write(json.dumps({"doc_id": did, "text": text}) + "\n")
print(f"wrote {len(docs)} docs")
PY

# Load via gRPC
python -m ingestion.batch_loader --path /tmp/smoke_corpus.jsonl \
    --mode grpc --config /tmp/cluster.local.yaml

echo ""
echo "=== /stats ==="
curl -s http://localhost:8000/stats | python -m json.tool

echo ""
echo "=== keyword search: 'distributed cloud' ==="
curl -s 'http://localhost:8000/search/keyword?q=distributed+cloud&k=5' | python -m json.tool

echo ""
echo "=== building vector index ==="
curl -s -X POST http://localhost:8000/admin/build_vector_index \
    -H 'Content-Type: application/json' \
    -d "{\"corpus_path\": \"/tmp/smoke_corpus.jsonl\", \"dim\": 32, \"max_vocab\": 500, \"min_df\": 1}" \
    | python -m json.tool

echo ""
echo "=== vector search: 'semantic similarity' ==="
curl -s -X POST http://localhost:8000/search/vector \
    -H 'Content-Type: application/json' \
    -d '{"q": "semantic similarity embeddings", "k": 5}' \
    | python -m json.tool

echo ""
echo "=== DONE — if you see ranked results above, the pipeline works ==="
