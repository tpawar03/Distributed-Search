"""Standalone TF-IDF utility.

Used by the coordinator's IDF pipeline and by benchmarks. The coordinator
already has inline tf-idf functions in coordinator/idf_coordinator.py; this
module wraps them as a class for reuse in tests and benchmarks.
"""
from __future__ import annotations
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from common.tokenize import tokenize


class TFIDFVectorizer:
    """Fit global IDF + produce sparse TF-IDF rows.

    Fitting API:
      fit(documents)    — build vocab + IDF from an iterable of raw texts.
    Transform API:
      transform_one(text) -> csr_matrix of shape (1, vocab_size)
      transform_many(texts) -> csr_matrix of shape (n, vocab_size)
    """

    def __init__(self, max_vocab: int = 50_000, min_df: int = 2):
        self.max_vocab = max_vocab
        self.min_df = min_df
        self.vocab: List[str] = []
        self.vocab_index: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.total_docs: int = 0

    def fit(self, texts: Iterable[str]) -> "TFIDFVectorizer":
        df: Dict[str, int] = defaultdict(int)
        n = 0
        for t in texts:
            tokens = set(tokenize(t))
            for tok in tokens:
                df[tok] += 1
            n += 1
        # Truncate vocab
        items = [(t, d) for t, d in df.items() if d >= self.min_df]
        items.sort(key=lambda kv: kv[1], reverse=True)
        vocab = sorted([t for t, _ in items[:self.max_vocab]])
        self.vocab = vocab
        self.vocab_index = {t: i for i, t in enumerate(vocab)}
        self.idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in vocab}
        self.total_docs = n
        return self

    def transform_one(self, text: str) -> csr_matrix:
        tokens = tokenize(text)
        tf: Dict[str, int] = defaultdict(int)
        for tok in tokens:
            tf[tok] += 1
        cols: List[int] = []
        vals: List[float] = []
        for term, freq in tf.items():
            ci = self.vocab_index.get(term)
            if ci is None:
                continue
            w = self.idf.get(term, 0.0)
            if w == 0.0:
                continue
            cols.append(ci)
            vals.append((1.0 + math.log(freq)) * w)
        rows = [0] * len(cols)
        return csr_matrix(
            (vals, (rows, cols)),
            shape=(1, len(self.vocab)),
            dtype=np.float32,
        )

    def transform_many(self, texts: Iterable[str]) -> csr_matrix:
        all_rows: List[int] = []
        all_cols: List[int] = []
        all_vals: List[float] = []
        n = 0
        for text in texts:
            tokens = tokenize(text)
            tf: Dict[str, int] = defaultdict(int)
            for tok in tokens:
                tf[tok] += 1
            for term, freq in tf.items():
                ci = self.vocab_index.get(term)
                if ci is None:
                    continue
                w = self.idf.get(term, 0.0)
                if w == 0.0:
                    continue
                all_rows.append(n)
                all_cols.append(ci)
                all_vals.append((1.0 + math.log(freq)) * w)
            n += 1
        return csr_matrix(
            (all_vals, (all_rows, all_cols)),
            shape=(n, len(self.vocab)),
            dtype=np.float32,
        )
