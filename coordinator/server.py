"""Coordinator entry point.

Loads cluster config, connects to all workers, starts REST API.
"""
from __future__ import annotations
import argparse
import os

import uvicorn

from common.config import ClusterConfig
from common.logging_utils import get_logger
from coordinator.worker_pool import WorkerPool
from coordinator.idf_coordinator import IDFState
from coordinator.query_router import QueryRouter
from coordinator.rest_api import create_app

log = get_logger("coordinator")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("CLUSTER_CONFIG", "cluster.yaml"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    cfg = ClusterConfig.load(args.config)
    port = args.port or cfg.coordinator_rest_port

    log.info(f"Connecting to {len(cfg.workers)} workers")
    pool = WorkerPool(cfg.workers)
    state = IDFState()
    router = QueryRouter(pool, state)

    app = create_app(pool, state, router)

    log.info(f"REST API on {args.host}:{port}")
    try:
        uvicorn.run(app, host=args.host, port=port, log_level="info")
    finally:
        pool.close()


if __name__ == "__main__":
    main()
