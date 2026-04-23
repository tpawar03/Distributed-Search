"""Kafka producer wrapper.

PART 2 (Tanmay). Publishes documents to the Kafka topic.
The partition key is doc_id; when used with a topic that has
`num_partitions == num_shards`, Kafka will route each message to the
partition matching the shard hash IF we pass the shard id explicitly.
For simplicity we use doc_id as key — consumers filter in broadcast mode,
or assign partitions manually in partition mode.
"""
from __future__ import annotations
from typing import Iterable, Optional
from kafka import KafkaProducer
from kafka.errors import KafkaError

from common.schemas import Document
from common.hashing import shard_for
from common.logging_utils import get_logger

log = get_logger("producer")


class DocumentProducer:
    def __init__(
        self,
        bootstrap: str,
        topic: str,
        num_shards: Optional[int] = None,
        acks: str = "1",
        linger_ms: int = 20,
        batch_size: int = 1 << 20,  # 1 MB
    ):
        self.topic = topic
        self.num_shards = num_shards
        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap,
            acks=acks,
            linger_ms=linger_ms,
            batch_size=batch_size,
            value_serializer=lambda v: v,
            key_serializer=lambda k: k.encode("utf-8") if isinstance(k, str) else k,
            max_request_size=16 * 1024 * 1024,
            compression_type="gzip",
        )

    def send(self, doc: Document) -> None:
        partition = None
        if self.num_shards is not None:
            partition = shard_for(doc.doc_id, self.num_shards)
        self._producer.send(
            self.topic,
            key=doc.doc_id,
            value=doc.to_kafka(),
            partition=partition,
        )

    def send_many(self, docs: Iterable[Document]) -> int:
        n = 0
        for d in docs:
            self.send(d)
            n += 1
        return n

    def flush(self, timeout: float = 60.0) -> None:
        self._producer.flush(timeout=timeout)

    def close(self) -> None:
        try:
            self._producer.flush(timeout=60.0)
        except KafkaError as e:
            log.warning(f"flush on close: {e}")
        self._producer.close(timeout=10)
