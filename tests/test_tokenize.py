"""Tokenizer and shard hashing tests."""
from common.tokenize import tokenize, STOPWORDS
from common.hashing import shard_for


def test_tokenize_basic():
    t = tokenize("The quick brown fox jumps over the lazy dog!")
    assert "the" not in t  # stopword
    assert "quick" in t
    assert "brown" in t


def test_tokenize_lowercase():
    t = tokenize("CLOUD Computing")
    assert t == ["cloud", "computing"]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_tokenize_min_len():
    t = tokenize("a bc def", min_len=3)
    assert "bc" not in t
    assert "def" in t


def test_shard_deterministic():
    # Same doc_id always routes to same shard
    assert shard_for("doc123", 4) == shard_for("doc123", 4)
    assert shard_for("doc123", 4) == shard_for("doc123", 4)


def test_shard_distribution():
    # 10000 docs across 4 shards should be roughly balanced
    counts = [0, 0, 0, 0]
    for i in range(10000):
        counts[shard_for(f"doc{i}", 4)] += 1
    # Each shard should have 20-30% of docs
    for c in counts:
        assert 2000 <= c <= 3000


def test_shard_invalid():
    import pytest
    with pytest.raises(ValueError):
        shard_for("x", 0)
