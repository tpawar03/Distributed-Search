"""Deterministic shard assignment.

Uses hashlib.md5 (stable across Python versions, unlike builtin hash()).
Given the same doc_id and num_shards, every component routes identically.
"""
from __future__ import annotations
import hashlib


def shard_for(doc_id: str, num_shards: int) -> int:
    if num_shards <= 0:
        raise ValueError("num_shards must be > 0")
    h = hashlib.md5(doc_id.encode("utf-8")).digest()
    # First 8 bytes as unsigned int, mod num_shards
    val = int.from_bytes(h[:8], "big", signed=False)
    return val % num_shards
