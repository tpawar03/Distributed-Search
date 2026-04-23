"""Shared configuration.

Reads cluster.yaml (checked into repo, edit per-deployment) and allows
env-var overrides for per-VM settings (SHARD_ID, WORKER_HOST, etc).
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import yaml


@dataclass
class WorkerEndpoint:
    shard_id: int
    host: str
    port: int

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass
class ClusterConfig:
    coordinator_host: str = "localhost"
    coordinator_grpc_port: int = 50050
    coordinator_rest_port: int = 8000
    workers: List[WorkerEndpoint] = field(default_factory=list)
    kafka_bootstrap: str = "localhost:9092"
    kafka_topic: str = "documents"
    # Indexing / vector config
    vector_dim: int = 256
    max_vocab_size: int = 50000
    tokenizer_min_len: int = 2
    tokenizer_max_len: int = 30

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ClusterConfig":
        path = Path(path or os.environ.get("CLUSTER_CONFIG", "cluster.yaml"))
        if not path.exists():
            # Sensible default for single-machine dev
            return cls(
                workers=[
                    WorkerEndpoint(shard_id=0, host="localhost", port=50051),
                    WorkerEndpoint(shard_id=1, host="localhost", port=50052),
                    WorkerEndpoint(shard_id=2, host="localhost", port=50053),
                ]
            )
        with open(path) as f:
            raw = yaml.safe_load(f)
        workers = [WorkerEndpoint(**w) for w in raw.get("workers", [])]
        return cls(
            coordinator_host=raw.get("coordinator_host", "localhost"),
            coordinator_grpc_port=raw.get("coordinator_grpc_port", 50050),
            coordinator_rest_port=raw.get("coordinator_rest_port", 8000),
            workers=workers,
            kafka_bootstrap=raw.get("kafka_bootstrap", "localhost:9092"),
            kafka_topic=raw.get("kafka_topic", "documents"),
            vector_dim=raw.get("vector_dim", 256),
            max_vocab_size=raw.get("max_vocab_size", 50000),
            tokenizer_min_len=raw.get("tokenizer_min_len", 2),
            tokenizer_max_len=raw.get("tokenizer_max_len", 30),
        )


# Per-VM identity, set by env var on worker startup
SHARD_ID = int(os.environ.get("SHARD_ID", "-1"))
WORKER_HOST = os.environ.get("WORKER_HOST", "0.0.0.0")
WORKER_PORT = int(os.environ.get("WORKER_PORT", "50051"))
