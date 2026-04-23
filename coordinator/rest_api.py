"""REST API exposed by the coordinator.

Endpoints:
  GET  /health
  GET  /stats                        - aggregate worker stats
  GET  /search/keyword?q=...&k=10
  POST /search/vector                {"q": "...", "k": 10}
  POST /admin/build_vector_index     {"corpus_path": "...", "dim": 256}
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from proto import search_pb2
from common.schemas import SearchResponse, ScoredDoc
from common.logging_utils import get_logger
from coordinator.worker_pool import WorkerPool
from coordinator.query_router import QueryRouter
from coordinator.idf_coordinator import IDFState, run_full_pipeline

log = get_logger("coordinator_api")


class VectorSearchBody(BaseModel):
    q: str
    k: int = 10


class BuildIndexBody(BaseModel):
    corpus_path: str
    dim: int = 256
    max_vocab: int = 50000
    max_sample_docs: int = 50000
    min_df: int = 2


def create_app(pool: WorkerPool, state: IDFState, router: QueryRouter) -> FastAPI:
    app = FastAPI(title="Distributed Search Coordinator")

    @app.get("/health")
    def health():
        return {"ok": True, "workers": len(pool.workers)}

    @app.get("/stats")
    def stats():
        responses = pool.broadcast("Stats", search_pb2.Empty(), timeout=10.0)
        out = []
        for w, r in zip(pool.workers, responses):
            if r is None:
                out.append({"shard_id": w.shard_id, "address": w.address, "reachable": False})
                continue
            out.append({
                "shard_id": r.shard_id,
                "address": w.address,
                "reachable": True,
                "num_docs": r.num_docs,
                "vocab_size": r.vocab_size,
                "vector_index_ready": r.vector_index_ready,
                "index_bytes": r.index_bytes,
            })
        return {
            "workers": out,
            "total_docs": sum(s.get("num_docs", 0) for s in out),
            "coordinator_idf_ready": state.components is not None,
            "coordinator_vocab_size": len(state.vocab),
        }

    @app.get("/search/keyword")
    def search_keyword(q: str = Query(...), k: int = Query(10, ge=1, le=1000)):
        results, latency, n_shards = router.keyword_search(q, k)
        return SearchResponse(
            query=q,
            mode="keyword",
            results=[ScoredDoc(doc_id=d, score=s) for d, s in results],
            latency_ms=latency,
            num_shards_queried=n_shards,
        )

    @app.post("/search/vector")
    def search_vector(body: VectorSearchBody):
        if state.components is None:
            raise HTTPException(
                status_code=503,
                detail="Vector index not built. POST /admin/build_vector_index first.",
            )
        results, latency, n_shards = router.vector_search(body.q, body.k)
        return SearchResponse(
            query=body.q,
            mode="vector",
            results=[ScoredDoc(doc_id=d, score=s) for d, s in results],
            latency_ms=latency,
            num_shards_queried=n_shards,
        )

    @app.post("/admin/build_vector_index")
    def build_vector_index(body: BuildIndexBody):
        path = Path(body.corpus_path)
        if not path.exists():
            raise HTTPException(status_code=400, detail=f"Corpus not found: {path}")
        try:
            run_full_pipeline(
                pool=pool,
                corpus_path=path,
                state=state,
                dim=body.dim,
                max_vocab=body.max_vocab,
                max_sample_docs=body.max_sample_docs,
                min_df=body.min_df,
            )
        except Exception as e:
            log.exception("build_vector_index failed")
            raise HTTPException(status_code=500, detail=str(e))
        return {"ok": True, "vocab_size": len(state.vocab), "dim": body.dim}

    return app
