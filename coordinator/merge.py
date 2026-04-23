"""Merge partial results from shards into a global top-K."""
from __future__ import annotations
import heapq
from typing import List, Tuple, Iterable


def merge_topk(
    shard_results: Iterable[List[Tuple[str, float]]],
    top_k: int,
) -> List[Tuple[str, float]]:
    """Merge per-shard (doc_id, score) lists into a global top-K.

    If the same doc_id appears from multiple shards (shouldn't happen with
    correct sharding, but possible during shard reassignment), we keep the
    max score.
    """
    best: dict[str, float] = {}
    for shard in shard_results:
        if not shard:
            continue
        for doc_id, score in shard:
            prev = best.get(doc_id)
            if prev is None or score > prev:
                best[doc_id] = score
    return heapq.nlargest(top_k, best.items(), key=lambda kv: kv[1])
