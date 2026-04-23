"""Query routing and response merging."""
from __future__ import annotations
import time
from typing import List, Tuple

import numpy as np

from proto import search_pb2
from common.tokenize import tokenize
from coordinator.worker_pool import WorkerPool
from coordinator.merge import merge_topk
from coordinator.idf_coordinator import IDFState


class QueryRouter:
    def __init__(self, pool: WorkerPool, state: IDFState):
        self.pool = pool
        self.state = state

    def keyword_search(self, query: str, top_k: int = 10) -> Tuple[List[Tuple[str, float]], float, int]:
        terms = tokenize(query)
        if not terms:
            return [], 0.0, 0
        t0 = time.perf_counter()
        req = search_pb2.KeywordQuery(terms=terms, top_k=top_k)
        responses = self.pool.broadcast("KeywordSearch", req, timeout=30.0)
        per_shard: List[List[Tuple[str, float]]] = []
        n_ok = 0
        for r in responses:
            if r is None:
                per_shard.append([])
                continue
            n_ok += 1
            per_shard.append([(d.doc_id, d.score) for d in r.docs])
        merged = merge_topk(per_shard, top_k)
        return merged, (time.perf_counter() - t0) * 1000.0, n_ok

    def vector_search(self, query: str, top_k: int = 10) -> Tuple[List[Tuple[str, float]], float, int]:
        vec = self.state.vectorize_query(query)
        if vec is None:
            return [], 0.0, 0
        t0 = time.perf_counter()
        req = search_pb2.VectorQuery(vector=vec.tolist(), top_k=top_k)
        responses = self.pool.broadcast("VectorSearch", req, timeout=30.0)
        per_shard: List[List[Tuple[str, float]]] = []
        n_ok = 0
        for r in responses:
            if r is None:
                per_shard.append([])
                continue
            n_ok += 1
            per_shard.append([(d.doc_id, d.score) for d in r.docs])
        merged = merge_topk(per_shard, top_k)
        return merged, (time.perf_counter() - t0) * 1000.0, n_ok
