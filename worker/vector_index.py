"""Per-worker vector index using FAISS.

PART 3 (Veda). Owns: TF-IDF -> dense vector projection + FAISS ANN search.

Pipeline:
  1. Coordinator collects local DFs (from all workers) and builds global IDF.
  2. Coordinator fits a TruncatedSVD on a sample of global TF-IDF vectors,
     producing a projection matrix (svd_dim x vocab_size).
  3. Coordinator broadcasts (IDF, vocab order, SVD matrix) to all workers
     via SetGlobalIDF.
  4. Each worker iterates its local docs, builds sparse TF-IDF, projects to
     dense vector, inserts into its local FAISS IndexHNSWFlat.
  5. On query, coordinator projects the query the same way (it holds the
     matrix) and calls VectorSearch on each shard.

Normalization: vectors are L2-normalized so inner-product = cosine similarity.
"""
from __future__ import annotations
import math
import threading
from typing import Dict, List, Tuple, Optional

import numpy as np
import faiss  # type: ignore


class VectorIndex:
    def __init__(self, shard_id: int):
        self.shard_id = shard_id
        self._lock = threading.RLock()

        # Set after SetGlobalIDF
        self._idf: Dict[str, float] = {}
        self._vocab_index: Dict[str, int] = {}  # term -> column
        self._components: Optional[np.ndarray] = None  # shape (svd_dim, vocab_size)
        self._dim: int = 0

        # FAISS state
        self._index: Optional[faiss.Index] = None
        self._id_to_docid: List[str] = []
        self._ready = False

    def set_global_idf(
        self,
        idf: Dict[str, float],
        vocab: List[str],
        components: np.ndarray,
        dim: int,
    ) -> None:
        with self._lock:
            self._idf = idf
            self._vocab_index = {t: i for i, t in enumerate(vocab)}
            self._components = components.astype(np.float32)
            self._dim = dim
            # Reset any existing FAISS index — global params changed
            self._index = None
            self._id_to_docid = []
            self._ready = False

    def has_global_idf(self) -> bool:
        return self._components is not None and bool(self._vocab_index)

    # ---------- Building ----------
    def _doc_to_dense(self, tf_map: Dict[str, int]) -> Optional[np.ndarray]:
        """Convert a {term: tf} map to a dense, SVD-projected, L2-normalized vector."""
        if self._components is None or not self._vocab_index:
            return None
        # Build sparse TF-IDF row: length = vocab_size
        vocab_size = len(self._vocab_index)
        sparse = np.zeros(vocab_size, dtype=np.float32)
        any_term = False
        for term, tf in tf_map.items():
            col = self._vocab_index.get(term)
            if col is None:
                continue
            w = self._idf.get(term, 0.0)
            if w == 0.0:
                continue
            sparse[col] = (1.0 + math.log(tf)) * w
            any_term = True
        if not any_term:
            return None
        # Project: dense = components @ sparse  (shape: svd_dim)
        dense = self._components @ sparse
        # L2 normalize
        norm = np.linalg.norm(dense)
        if norm == 0:
            return None
        dense /= norm
        return dense.astype(np.float32)

    def build_from_docs(
        self, docs: List[Tuple[str, Dict[str, int]]]
    ) -> int:
        """Build FAISS index from a list of (doc_id, {term: tf}).

        Returns number of vectors added.
        """
        with self._lock:
            if self._components is None:
                raise RuntimeError("Global IDF/SVD not set. Call set_global_idf first.")

            vectors: List[np.ndarray] = []
            doc_ids: List[str] = []
            for doc_id, tf_map in docs:
                v = self._doc_to_dense(tf_map)
                if v is None:
                    continue
                vectors.append(v)
                doc_ids.append(doc_id)

            if not vectors:
                self._index = None
                self._id_to_docid = []
                self._ready = True
                return 0

            mat = np.vstack(vectors).astype(np.float32)
            # HNSW for fast ANN; inner-product metric (vectors are L2-normed -> cosine)
            index = faiss.IndexHNSWFlat(self._dim, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 64
            index.hnsw.efSearch = 32
            index.add(mat)

            self._index = index
            self._id_to_docid = doc_ids
            self._ready = True
            return len(doc_ids)

    # ---------- Query ----------
    def search(self, query_vec: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        with self._lock:
            if not self._ready or self._index is None or not self._id_to_docid:
                return []
            q = query_vec.astype(np.float32).reshape(1, -1)
            # Normalize query too (in case caller didn't)
            n = np.linalg.norm(q)
            if n > 0:
                q = q / n
            k = min(top_k, len(self._id_to_docid))
            scores, idx = self._index.search(q, k)
            out: List[Tuple[str, float]] = []
            for score, i in zip(scores[0], idx[0]):
                if i < 0 or i >= len(self._id_to_docid):
                    continue
                out.append((self._id_to_docid[i], float(score)))
            return out

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    def size(self) -> int:
        with self._lock:
            return len(self._id_to_docid)
