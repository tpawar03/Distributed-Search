"""Coordinator's gRPC client pool to workers."""
from __future__ import annotations
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed

import grpc

from proto import search_pb2, search_pb2_grpc
from common.config import WorkerEndpoint


class WorkerPool:
    def __init__(self, workers: List[WorkerEndpoint]):
        self.workers = workers
        self._channels: Dict[int, grpc.Channel] = {}
        self._stubs: Dict[int, search_pb2_grpc.WorkerStub] = {}
        for w in workers:
            ch = grpc.insecure_channel(
                w.address,
                options=[
                    ("grpc.max_send_message_length", 64 * 1024 * 1024),
                    ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ],
            )
            self._channels[w.shard_id] = ch
            self._stubs[w.shard_id] = search_pb2_grpc.WorkerStub(ch)
        self._executor = ThreadPoolExecutor(max_workers=max(8, len(workers) * 2))

    def stub(self, shard_id: int) -> search_pb2_grpc.WorkerStub:
        return self._stubs[shard_id]

    def broadcast(self, method_name: str, request, timeout: float = 10.0):
        """Call the same method on every worker in parallel. Returns list of responses
        in shard_id order (None on failure)."""
        futs = {}
        for w in self.workers:
            stub = self._stubs[w.shard_id]
            method = getattr(stub, method_name)
            futs[self._executor.submit(method, request, timeout=timeout)] = w.shard_id

        results: Dict[int, object] = {}
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                results[sid] = fut.result()
            except Exception as e:
                results[sid] = None
        return [results.get(w.shard_id) for w in self.workers]

    def close(self):
        self._executor.shutdown(wait=False)
        for ch in self._channels.values():
            ch.close()
