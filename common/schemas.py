"""Document schema — the Kafka message format and internal doc representation."""
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional
import json


class Document(BaseModel):
    """A document as it flows through Kafka and into workers."""
    doc_id: str
    text: str
    title: Optional[str] = None
    source: Optional[str] = None
    timestamp: Optional[float] = None

    def to_kafka(self) -> bytes:
        return self.model_dump_json().encode("utf-8")

    @classmethod
    def from_kafka(cls, raw: bytes) -> "Document":
        return cls.model_validate_json(raw)


class ScoredDoc(BaseModel):
    doc_id: str
    score: float


class SearchResponse(BaseModel):
    query: str
    mode: str  # "keyword" or "vector"
    results: list[ScoredDoc]
    latency_ms: float
    num_shards_queried: int
