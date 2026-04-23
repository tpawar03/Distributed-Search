"""SVD dimensionality reducer.

Thin wrapper around sklearn.TruncatedSVD that also L2-normalizes the
output vectors so cosine similarity == inner product. Used for offline
benchmarks; the coordinator's live pipeline uses the bare sklearn API.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class SVDReducer:
    def __init__(self, dim: int = 256, random_state: int = 42):
        self.dim = dim
        self.random_state = random_state
        self._svd: Optional[TruncatedSVD] = None

    def fit(self, tfidf: csr_matrix) -> "SVDReducer":
        max_dim = min(tfidf.shape) - 1
        d = max(1, min(self.dim, max_dim))
        self._svd = TruncatedSVD(n_components=d, random_state=self.random_state)
        self._svd.fit(tfidf)
        self.dim = d
        return self

    def components(self) -> np.ndarray:
        assert self._svd is not None, "call fit first"
        return self._svd.components_.astype(np.float32)  # (dim, vocab)

    def transform(self, tfidf: csr_matrix) -> np.ndarray:
        assert self._svd is not None, "call fit first"
        dense = self._svd.transform(tfidf).astype(np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms
