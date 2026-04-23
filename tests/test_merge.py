"""Top-k merge tests."""
from coordinator.merge import merge_topk


def test_merge_basic():
    shard1 = [("a", 5.0), ("b", 3.0)]
    shard2 = [("c", 4.0), ("d", 2.0)]
    merged = merge_topk([shard1, shard2], top_k=3)
    assert [d for d, _ in merged] == ["a", "c", "b"]


def test_merge_dedup_keeps_max():
    shard1 = [("a", 3.0)]
    shard2 = [("a", 5.0)]  # same doc, higher score
    merged = merge_topk([shard1, shard2], top_k=1)
    assert merged[0] == ("a", 5.0)


def test_merge_empty():
    assert merge_topk([], top_k=5) == []
    assert merge_topk([[], []], top_k=5) == []


def test_merge_top_k_limit():
    shards = [[(f"d{i}", float(i)) for i in range(10)]]
    merged = merge_topk(shards, top_k=3)
    assert len(merged) == 3
    assert merged[0] == ("d9", 9.0)
