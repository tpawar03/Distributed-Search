"""TF-IDF + SVD + vector index integration tests."""
import math
import numpy as np
import pytest

from vectorizer.tfidf import TFIDFVectorizer
from vectorizer.svd_reducer import SVDReducer
from worker.vector_index import VectorIndex


SAMPLE_DOCS = [
    ("d1", "cloud computing is on demand compute and storage"),
    ("d2", "distributed systems coordinate across many nodes"),
    ("d3", "information retrieval uses inverted indexes and tokenization"),
    ("d4", "vector embeddings encode semantic similarity in dense space"),
    ("d5", "nearest neighbor search finds similar vectors approximately"),
    ("d6", "kafka streams enable real time distributed data ingestion"),
    ("d7", "mapreduce framework simplifies parallel processing"),
    ("d8", "tf idf weights terms by frequency and rarity"),
] * 3  # duplicate to give SVD enough samples


def test_tfidf_fit_transform():
    v = TFIDFVectorizer(max_vocab=100, min_df=1)
    texts = [t for _, t in SAMPLE_DOCS]
    v.fit(texts)
    assert len(v.vocab) > 0
    X = v.transform_many(texts)
    assert X.shape[0] == len(texts)
    assert X.shape[1] == len(v.vocab)


def test_svd_dimension_clamp():
    # SVD dim should clamp to min(samples, features) - 1
    v = TFIDFVectorizer(max_vocab=100, min_df=1)
    v.fit([t for _, t in SAMPLE_DOCS])
    X = v.transform_many([t for _, t in SAMPLE_DOCS])
    svd = SVDReducer(dim=1000).fit(X)
    assert svd.dim < min(X.shape)


def test_vector_index_end_to_end():
    # Full pipeline: fit TF-IDF + SVD, push into VectorIndex, query.
    texts = [t for _, t in SAMPLE_DOCS]
    doc_ids = [d for d, _ in SAMPLE_DOCS]

    v = TFIDFVectorizer(max_vocab=200, min_df=1).fit(texts)
    X = v.transform_many(texts)
    svd = SVDReducer(dim=16).fit(X)
    components = svd.components()

    vi = VectorIndex(shard_id=0)
    vi.set_global_idf(
        idf=v.idf,
        vocab=v.vocab,
        components=components,
        dim=svd.dim,
    )

    # Build from {doc_id -> {term -> tf}}
    from common.tokenize import tokenize
    from collections import defaultdict
    docs = []
    for doc_id, text in zip(doc_ids, texts):
        tf = defaultdict(int)
        for tok in tokenize(text):
            tf[tok] += 1
        docs.append((doc_id, dict(tf)))
    n = vi.build_from_docs(docs)
    assert n > 0
    assert vi.is_ready()

    # Query: vectorize a similar phrase, expect relevant docs in top-k.
    q_tf = defaultdict(int)
    for tok in tokenize("semantic similarity vector search"):
        q_tf[tok] += 1
    # Build sparse -> project -> normalize (same path VectorIndex uses internally)
    sparse = np.zeros(len(v.vocab), dtype=np.float32)
    for term, freq in q_tf.items():
        ci = v.vocab_index.get(term)
        if ci is None:
            continue
        sparse[ci] = (1.0 + math.log(freq)) * v.idf.get(term, 0.0)
    dense = components @ sparse
    dense = dense / (np.linalg.norm(dense) + 1e-12)

    results = vi.search(dense, top_k=5)
    assert len(results) > 0
    top_ids = [r[0] for r in results]
    # d4 or d5 (vector/embedding/similarity docs) should appear in top results
    assert any(d in top_ids for d in ("d4", "d5"))
