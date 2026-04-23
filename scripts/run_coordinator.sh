#!/usr/bin/env bash
# Start the coordinator. Run on VM0.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f proto/search_pb2.py ]]; then
    echo "Generating proto stubs..."
    bash scripts/gen_proto.sh
fi

: "${CLUSTER_CONFIG:=cluster.yaml}"
export CLUSTER_CONFIG
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

exec python -m coordinator.server --config "$CLUSTER_CONFIG" "$@"
