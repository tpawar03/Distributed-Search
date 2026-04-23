"""Global IDF + SVD coordination.

Two-pass setup, MapReduce-style:
  Pass 1 (aggregate): Each worker already holds local doc-frequency tables
    from indexing. Coordinator calls GetDocumentFrequencies on every worker
    and sums to get global DFs and global N.
  Pass 2 (fit):       Coordinator reads a sample corpus (the same batch file
    used to seed workers, OR a representative slice), builds a sparse
    TF-IDF matrix with global IDF, fits TruncatedSVD to `dim` components.
  Broadcast:          Coordinator calls SetGlobalIDF on every worker with
    (idf map, vocab order, SVD components matrix). Then BuildVectorIndex
    so every worker projects its local postings -> dense -> FAISS.

The coordinator keeps IDF/vocab/SVD in memory to vectorize query strings.
"""
from __future__ import annotations
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from proto import search_pb2
from common.tokenize import tokenize
from common.schemas import Document
from common.logging_utils import get_logger
from coordinator.worker_pool import WorkerPool

log = get_logger("idf_coordinator")


def aggregate_dfs(pool: WorkerPool) -> Tuple[Dict[str, int], int]:
    req = search_pb2.DFRequest()
    responses = pool.broadcast("GetDocumentFrequencies", req, timeout=120.0)
    global_df: Dict[str, int] = defaultdict(int)
    total_docs = 0
    for r in responses:
        if r is None:
            log.warning("A worker failed GetDocumentFrequencies; results will be skewed")
            continue
        for term, df in r.doc_frequencies.items():
            global_df[term] += df
        total_docs += r.num_docs
    return dict(global_df), total_docs


def truncate_vocab(df: Dict[str, int], max_vocab: int, min_df: int = 2) -> List[str]:
    items = [(t, d) for t, d in df.items() if d >= min_df]
    items.sort(key=lambda kv: kv[1], reverse=True)
    vocab = [t for t, _ in items[:max_vocab]]
    vocab.sort()  # deterministic column order
    return vocab


def compute_idf(df: Dict[str, int], vocab: List[str], total_docs: int) -> Dict[str, float]:
    n = max(total_docs, 1)
    return {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in vocab}


def tfidf_row_from_tokens(
    tokens: List[str],
    vocab_index: Dict[str, int],
    idf: Dict[str, float],
) -> Tuple[List[int], List[float]]:
    tf: Dict[str, int] = defaultdict(int)
    for t in tokens:
        tf[t] += 1
    cols: List[int] = []
    vals: List[float] = []
    for term, freq in tf.items():
        ci = vocab_index.get(term)
        if ci is None:
            continue
        w = idf.get(term, 0.0)
        if w == 0.0:
            continue
        cols.append(ci)
        vals.append((1.0 + math.log(freq)) * w)
    return cols, vals


def build_tfidf_matrix_from_corpus(
    corpus_path: Path,
    vocab: List[str],
    idf: Dict[str, float],
    max_docs: int = 50_000,
) -> csr_matrix:
    """Build a sparse TF-IDF matrix by streaming a JSONL corpus file."""
    vocab_index = {t: i for i, t in enumerate(vocab)}
    n_terms = len(vocab)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    n_docs = 0
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if n_docs >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            try:
                d = Document.model_validate_json(line)
            except Exception:
                continue
            tokens = tokenize(d.text)
            if not tokens:
                continue
            c, v = tfidf_row_from_tokens(tokens, vocab_index, idf)
            if not c:
                continue
            rows.extend([n_docs] * len(c))
            cols.extend(c)
            vals.extend(v)
            n_docs += 1
    if n_docs == 0:
        raise ValueError(f"No documents loaded from {corpus_path}")
    mat = csr_matrix((vals, (rows, cols)), shape=(n_docs, n_terms), dtype=np.float32)
    return mat


def fit_svd(tfidf: csr_matrix, dim: int, random_state: int = 42) -> np.ndarray:
    # TruncatedSVD needs n_components <= min(n_samples, n_features)
    max_dim = min(tfidf.shape) - 1
    dim = max(1, min(dim, max_dim))
    svd = TruncatedSVD(n_components=dim, random_state=random_state)
    svd.fit(tfidf)
    return svd.components_.astype(np.float32)  # (dim, vocab_size)


def broadcast_idf(
    pool: WorkerPool,
    idf: Dict[str, float],
    vocab: List[str],
    components: np.ndarray,
    total_docs: int,
) -> None:
    dim, vsize = components.shape
    assert vsize == len(vocab), f"components vocab {vsize} != vocab len {len(vocab)}"
    update = search_pb2.IDFUpdate(
        idf=idf,
        total_docs=total_docs,
        svd_components=components.flatten().tolist(),
        svd_dim=dim,
        svd_vocab_size=vsize,
        vocab=vocab,
    )
    responses = pool.broadcast("SetGlobalIDF", update, timeout=300.0)
    for i, r in enumerate(responses):
        if r is None or not r.ok:
            log.warning(f"SetGlobalIDF failed on worker idx {i}: {r}")


def trigger_build_vector_index(pool: WorkerPool, dim: int) -> None:
    req = search_pb2.BuildRequest(dimension=dim, force=True)
    responses = pool.broadcast("BuildVectorIndex", req, timeout=1800.0)
    for i, r in enumerate(responses):
        if r is None or not r.ok:
            log.warning(f"BuildVectorIndex failed on worker idx {i}: {r}")
        else:
            log.info(f"Worker idx {i}: {r.message}")


class IDFState:
    """Coordinator-side cache so we can vectorize queries at request time."""
    def __init__(self):
        self.vocab: List[str] = []
        self.vocab_index: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.components: np.ndarray | None = None
        self.total_docs: int = 0

    def vectorize_query(self, text: str) -> np.ndarray | None:
        if self.components is None or not self.vocab_index:
            return None
        tokens = tokenize(text)
        if not tokens:
            return None
        cols, vals = tfidf_row_from_tokens(tokens, self.vocab_index, self.idf)
        if not cols:
            return None
        sparse = np.zeros(len(self.vocab), dtype=np.float32)
        for c, v in zip(cols, vals):
            sparse[c] = v
        dense = self.components @ sparse
        n = np.linalg.norm(dense)
        if n == 0:
            return None
        return (dense / n).astype(np.float32)


def run_full_pipeline(
    pool: WorkerPool,
    corpus_path: Path,
    state: IDFState,
    dim: int = 256,
    max_vocab: int = 50_000,
    max_sample_docs: int = 50_000,
    min_df: int = 2,
) -> None:
    log.info("Pass 1: aggregating DFs from workers")
    df, total_docs = aggregate_dfs(pool)
    log.info(f"  global_df_terms={len(df)} total_docs={total_docs}")

    vocab = truncate_vocab(df, max_vocab, min_df=min_df)
    log.info(f"  truncated_vocab={len(vocab)} (min_df={min_df})")

    idf = compute_idf(df, vocab, total_docs)

    log.info(f"Pass 2: building TF-IDF matrix from {corpus_path} (max {max_sample_docs} docs)")
    tfidf = build_tfidf_matrix_from_corpus(corpus_path, vocab, idf, max_docs=max_sample_docs)
    log.info(f"  tfidf_shape={tfidf.shape} nnz={tfidf.nnz}")

    log.info(f"Fitting TruncatedSVD dim={dim}")
    components = fit_svd(tfidf, dim)
    log.info(f"  components_shape={components.shape}")

    # Cache on coordinator for query-time vectorization
    state.vocab = vocab
    state.vocab_index = {t: i for i, t in enumerate(vocab)}
    state.idf = idf
    state.components = components
    state.total_docs = total_docs

    log.info("Broadcasting IDF + SVD to workers")
    broadcast_idf(pool, idf, vocab, components, total_docs)

    log.info("Triggering BuildVectorIndex on all workers")
    trigger_build_vector_index(pool, components.shape[0])

    log.info("Pipeline complete")
