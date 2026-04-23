#!/usr/bin/env bash
# Start a worker. Set SHARD_ID per-VM (0, 1, 2, ...).
#   SHARD_ID=0 bash scripts/run_worker.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f proto/search_pb2.py ]]; then
    echo "Generating proto stubs..."
    bash scripts/gen_proto.sh
fi

: "${SHARD_ID:?SHARD_ID must be set (e.g. SHARD_ID=0)}"
: "${WORKER_PORT:=50051}"
: "${WORKER_HOST:=0.0.0.0}"
: "${CLUSTER_CONFIG:=cluster.yaml}"
export SHARD_ID WORKER_PORT WORKER_HOST CLUSTER_CONFIG
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

exec python -m worker.server \
    --shard-id "$SHARD_ID" \
    --port "$WORKER_PORT" \
    --host "$WORKER_HOST" \
    --config "$CLUSTER_CONFIG" \
    "$@"
