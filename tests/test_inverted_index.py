"""Inverted index unit tests. Run with `pytest tests/`."""
import pytest
from worker.inverted_index import InvertedIndex


def test_add_and_count():
    idx = InvertedIndex(shard_id=0)
    idx.add("d1", ["cloud", "computing", "is", "great"])
    idx.add("d2", ["distributed", "systems", "cloud"])
    assert idx.num_docs() == 2
    assert idx.vocab_size() == 6


def test_keyword_search_basic():
    idx = InvertedIndex(shard_id=0)
    idx.add("d1", ["cloud", "computing"])
    idx.add("d2", ["distributed", "systems"])
    idx.add("d3", ["cloud", "cloud", "cloud"])  # highest tf for cloud

    results = idx.keyword_search(["cloud"], top_k=3)
    assert len(results) == 2
    top_doc_id, _ = results[0]
    assert top_doc_id == "d3"  # highest tf


def test_idempotent_reindex():
    idx = InvertedIndex(shard_id=0)
    idx.add("d1", ["a", "b", "c"])
    idx.add("d1", ["x", "y"])  # overwrite
    assert idx.num_docs() == 1
    # Old terms should be gone
    results = idx.keyword_search(["a"], top_k=5)
    assert len(results) == 0
    results = idx.keyword_search(["x"], top_k=5)
    assert len(results) == 1


def test_document_frequencies():
    idx = InvertedIndex(shard_id=0)
    idx.add("d1", ["a", "b"])
    idx.add("d2", ["b", "c"])
    idx.add("d3", ["a", "b", "c"])
    df = idx.document_frequencies()
    assert df["a"] == 2
    assert df["b"] == 3
    assert df["c"] == 2


def test_external_idf():
    idx = InvertedIndex(shard_id=0)
    idx.add("d1", ["rare", "common", "common"])
    idx.add("d2", ["common", "common"])
    idf = {"rare": 5.0, "common": 0.1}
    results = idx.keyword_search(["rare", "common"], top_k=2, idf=idf)
    # d1 scores higher because 'rare' has much higher idf weight
    assert results[0][0] == "d1"


def test_iter_docs():
    idx = InvertedIndex(shard_id=0)
    idx.add("d1", ["a", "b"])
    idx.add("d2", ["b", "c"])
    out = dict(idx.iter_docs())
    assert set(out.keys()) == {"d1", "d2"}
    assert out["d1"] == {"a": 1, "b": 1}
    assert out["d2"] == {"b": 1, "c": 1}
