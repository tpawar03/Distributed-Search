"""Kafka consumer integrated into the worker.

PART 2 (Tanmay). Owns: streaming ingestion from Kafka -> inverted index.

Each worker consumes from the shared Kafka topic. Messages are already
sharded to the correct worker by the producer using common.hashing.shard_for,
so consumers index everything they see. (This keeps Kafka partitioning simple:
we use the hash as the partition key and let the producer's partitioner place
messages on the right partition, or we use a dedicated topic-per-shard setup.
For this project, producer-side shard routing is simpler and clearly correct.)

If you prefer to use a single topic with num_partitions == num_workers and let
Kafka route by key, that also works — each worker subscribes to its own
partition (assigned via consumer group with manual partition assignment).
This file supports either mode; see `mode` parameter.
"""
from __future__ import annotations
import threading
from typing import Callable, Optional

from kafka import KafkaConsumer, TopicPartition

from common.schemas import Document
from common.logging_utils import get_logger

log = get_logger("kafka_consumer")


class WorkerKafkaConsumer:
    def __init__(
        self,
        bootstrap: str,
        topic: str,
        shard_id: int,
        num_shards: int,
        on_document: Callable[[Document], None],
        mode: str = "broadcast",  # "broadcast" or "partition"
        group_id_prefix: str = "search-worker",
    ):
        self.bootstrap = bootstrap
        self.topic = topic
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.on_document = on_document
        self.mode = mode
        # One consumer group per shard in broadcast mode ensures each worker
        # sees every message (the producer already filters by shard in the payload);
        # in partition mode, consumers share the same group and split partitions.
        if mode == "broadcast":
            self.group_id = f"{group_id_prefix}-{shard_id}"
        else:
            self.group_id = group_id_prefix

        self._consumer: Optional[KafkaConsumer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def _build_consumer(self) -> KafkaConsumer:
        if self.mode == "partition":
            c = KafkaConsumer(
                bootstrap_servers=self.bootstrap,
                group_id=self.group_id,
                enable_auto_commit=True,
                auto_offset_reset="earliest",
                value_deserializer=lambda v: v,
            )
            # Manually assign this worker's partition
            tp = TopicPartition(self.topic, self.shard_id)
            c.assign([tp])
            return c
        # broadcast mode: subscribe to the whole topic, filter in code
        return KafkaConsumer(
            self.topic,
            bootstrap_servers=self.bootstrap,
            group_id=self.group_id,
            enable_auto_commit=True,
            auto_offset_reset="earliest",
            value_deserializer=lambda v: v,
        )

    def _run(self) -> None:
        from common.hashing import shard_for
        log.info(f"Consumer starting shard={self.shard_id} mode={self.mode}")
        self._consumer = self._build_consumer()
        try:
            for msg in self._consumer:
                if self._stop.is_set():
                    break
                try:
                    doc = Document.from_kafka(msg.value)
                except Exception as e:
                    log.warning(f"Bad message: {e}")
                    continue
                # In broadcast mode, filter locally to the right shard.
                if self.mode == "broadcast":
                    if shard_for(doc.doc_id, self.num_shards) != self.shard_id:
                        continue
                try:
                    self.on_document(doc)
                except Exception as e:
                    log.error(f"on_document failed for {doc.doc_id}: {e}")
        finally:
            if self._consumer is not None:
                self._consumer.close()
            log.info(f"Consumer stopped shard={self.shard_id}")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._consumer is not None:
            try:
                self._consumer.wakeup()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
