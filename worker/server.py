"""Worker gRPC server.

PART 1 (Juman) owns the server skeleton and inverted-index RPCs.
PART 3 (Veda) owns the vector-index RPCs (BuildVectorIndex, VectorSearch,
              GetDocumentFrequencies, SetGlobalIDF).
PART 2 (Tanmay) owns the Kafka consumer hook (starts in main()).

All three parts can develop independently against this file because each
owns different RPC method bodies.
"""
from __future__ import annotations
import argparse
import os
import signal
import sys
import time
from concurrent import futures

import grpc
import numpy as np

# Generated stubs
from proto import search_pb2, search_pb2_grpc

from common.config import ClusterConfig
from common.logging_utils import get_logger
from common.tokenize import tokenize
from common.schemas import Document

from worker.inverted_index import InvertedIndex
from worker.vector_index import VectorIndex
from worker.kafka_consumer import WorkerKafkaConsumer

log = get_logger("worker")


class WorkerServicer(search_pb2_grpc.WorkerServicer):
    def __init__(self, shard_id: int, num_shards: int):
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.inv = InvertedIndex(shard_id)
        self.vec = VectorIndex(shard_id)
        # Global IDF cached for keyword scoring after SetGlobalIDF
        self._global_idf: dict[str, float] | None = None

    # ---------- PART 1: Juman ----------
    def IndexDocument(self, request, context):
        tokens = list(request.tokens) if request.tokens else tokenize(request.text)
        self.inv.add(request.doc_id, tokens)
        return search_pb2.IndexResponse(ok=True)

    def IndexBatch(self, request, context):
        ok = 0
        fail = 0
        for d in request.docs:
            try:
                tokens = list(d.tokens) if d.tokens else tokenize(d.text)
                self.inv.add(d.doc_id, tokens)
                ok += 1
            except Exception as e:
                log.warning(f"IndexBatch failure: {e}")
                fail += 1
        return search_pb2.IndexBatchResponse(indexed=ok, failed=fail)

    def KeywordSearch(self, request, context):
        t0 = time.perf_counter_ns()
        results = self.inv.keyword_search(
            list(request.terms),
            request.top_k or 10,
            idf=self._global_idf,
        )
        latency = (time.perf_counter_ns() - t0) // 1000
        return search_pb2.ShardResults(
            docs=[search_pb2.ScoredDoc(doc_id=d, score=s) for d, s in results],
            shard_id=self.shard_id,
            latency_us=latency,
        )

    def Stats(self, request, context):
        return search_pb2.WorkerStats(
            num_docs=self.inv.num_docs(),
            vocab_size=self.inv.vocab_size(),
            shard_id=self.shard_id,
            vector_index_ready=self.vec.is_ready(),
            index_bytes=self.inv.estimated_bytes(),
        )

    def Flush(self, request, context):
        # No-op for the in-memory version. Hook for future persistence.
        return search_pb2.Ack(ok=True, message="flushed")

    # ---------- PART 3: Veda ----------
    def GetDocumentFrequencies(self, request, context):
        dfs = self.inv.document_frequencies()
        return search_pb2.DFResponse(
            doc_frequencies=dfs,
            num_docs=self.inv.num_docs(),
        )

    def SetGlobalIDF(self, request, context):
        try:
            idf = dict(request.idf)
            vocab = list(request.vocab)
            dim = request.svd_dim
            vsize = request.svd_vocab_size
            if dim <= 0 or vsize <= 0:
                return search_pb2.Ack(ok=False, message="svd_dim/vocab_size missing")
            if len(request.svd_components) != dim * vsize:
                return search_pb2.Ack(
                    ok=False,
                    message=f"svd_components size {len(request.svd_components)} != {dim}*{vsize}",
                )
            comp = np.array(request.svd_components, dtype=np.float32).reshape(dim, vsize)
            self.vec.set_global_idf(idf=idf, vocab=vocab, components=comp, dim=dim)
            self._global_idf = idf  # also use for keyword scoring
            log.info(f"SetGlobalIDF OK dim={dim} vocab={vsize} total_docs={request.total_docs}")
            return search_pb2.Ack(ok=True, message="idf set")
        except Exception as e:
            log.error(f"SetGlobalIDF failed: {e}")
            return search_pb2.Ack(ok=False, message=str(e))

    def BuildVectorIndex(self, request, context):
        try:
            if not self.vec.has_global_idf():
                return search_pb2.Ack(ok=False, message="global idf not set")
            docs = list(self.inv.iter_docs())
            n = self.vec.build_from_docs(docs)
            log.info(f"Built vector index: {n} vectors")
            return search_pb2.Ack(ok=True, message=f"built {n} vectors")
        except Exception as e:
            log.error(f"BuildVectorIndex failed: {e}")
            return search_pb2.Ack(ok=False, message=str(e))

    def VectorSearch(self, request, context):
        t0 = time.perf_counter_ns()
        q = np.array(request.vector, dtype=np.float32)
        results = self.vec.search(q, request.top_k or 10)
        latency = (time.perf_counter_ns() - t0) // 1000
        return search_pb2.ShardResults(
            docs=[search_pb2.ScoredDoc(doc_id=d, score=s) for d, s in results],
            shard_id=self.shard_id,
            latency_us=latency,
        )


def _on_kafka_document(servicer: WorkerServicer, doc: Document) -> None:
    servicer.inv.add_text(doc.doc_id, doc.text)


def serve():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-id", type=int, default=int(os.environ.get("SHARD_ID", "0")))
    parser.add_argument("--port", type=int, default=int(os.environ.get("WORKER_PORT", "50051")))
    parser.add_argument("--host", default=os.environ.get("WORKER_HOST", "0.0.0.0"))
    parser.add_argument("--config", default=os.environ.get("CLUSTER_CONFIG", "cluster.yaml"))
    parser.add_argument("--no-kafka", action="store_true", help="Skip Kafka consumer (useful for tests)")
    parser.add_argument("--kafka-mode", default="broadcast", choices=["broadcast", "partition"])
    args = parser.parse_args()

    cfg = ClusterConfig.load(args.config)
    num_shards = len(cfg.workers)
    if num_shards == 0:
        log.error("No workers configured in cluster.yaml")
        sys.exit(1)

    servicer = WorkerServicer(shard_id=args.shard_id, num_shards=num_shards)

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=16),
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    search_pb2_grpc.add_WorkerServicer_to_server(servicer, server)
    server.add_insecure_port(f"{args.host}:{args.port}")
    server.start()
    log.info(f"Worker gRPC listening on {args.host}:{args.port} shard_id={args.shard_id}")

    # Start Kafka consumer
    consumer = None
    if not args.no_kafka:
        consumer = WorkerKafkaConsumer(
            bootstrap=cfg.kafka_bootstrap,
            topic=cfg.kafka_topic,
            shard_id=args.shard_id,
            num_shards=num_shards,
            on_document=lambda d: _on_kafka_document(servicer, d),
            mode=args.kafka_mode,
        )
        consumer.start()

    def _shutdown(signum, frame):
        log.info(f"Signal {signum} received, shutting down")
        if consumer is not None:
            consumer.stop()
        server.stop(grace=5).wait()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
