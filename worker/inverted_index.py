"""Distributed inverted index — per-worker shard.

PART 1 (Juman). Owns: local posting lists, local DF table, keyword scoring.

Design:
  term -> {doc_id: term_freq}
  doc_id -> doc_length (for BM25 / normalization)
Thread-safe via a coarse RLock; acceptable for class-scale throughput.
The coordinator handles merging across shards.
"""
from __future__ import annotations
import math
import threading
from collections import defaultdict
from typing import Dict, List, Tuple, Iterable

from common.tokenize import tokenize


class InvertedIndex:
    def __init__(self, shard_id: int):
        self.shard_id = shard_id
        # term -> {doc_id -> tf}
        self._postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        # doc_id -> token count (for length normalization)
        self._doc_len: Dict[str, int] = {}
        self._lock = threading.RLock()

    # ---------- Indexing ----------
    def add(self, doc_id: str, tokens: List[str]) -> None:
        if not tokens:
            return
        tf: Dict[str, int] = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        with self._lock:
            # If doc_id already present, remove its old postings first (idempotent re-index)
            if doc_id in self._doc_len:
                self._remove_locked(doc_id)
            for term, freq in tf.items():
                self._postings[term][doc_id] = freq
            self._doc_len[doc_id] = len(tokens)

    def add_text(self, doc_id: str, text: str) -> None:
        self.add(doc_id, tokenize(text))

    def _remove_locked(self, doc_id: str) -> None:
        # Caller holds the lock.
        # Find all terms appearing in this doc.
        # Note: this is O(vocab) per delete; fine for a class project.
        empty = []
        for term, plist in self._postings.items():
            if doc_id in plist:
                del plist[doc_id]
                if not plist:
                    empty.append(term)
        for term in empty:
            del self._postings[term]
        self._doc_len.pop(doc_id, None)

    # ---------- Stats ----------
    def num_docs(self) -> int:
        with self._lock:
            return len(self._doc_len)

    def vocab_size(self) -> int:
        with self._lock:
            return len(self._postings)

    def document_frequencies(self) -> Dict[str, int]:
        """Local DF table used by the coordinator to build global IDF."""
        with self._lock:
            return {term: len(plist) for term, plist in self._postings.items()}

    # ---------- Query ----------
    def keyword_search(
        self, terms: List[str], top_k: int, idf: Dict[str, float] | None = None
    ) -> List[Tuple[str, float]]:
        """Score docs by sum of TF*IDF across query terms.

        If idf is None we use local-shard IDF as a fallback (useful when the
        coordinator hasn't broadcast global IDF yet). For real runs, the
        coordinator passes global IDF.
        """
        with self._lock:
            n_docs = max(len(self._doc_len), 1)
            scores: Dict[str, float] = defaultdict(float)
            for term in terms:
                plist = self._postings.get(term)
                if not plist:
                    continue
                if idf is not None:
                    w = idf.get(term, 0.0)
                else:
                    w = math.log((n_docs + 1) / (len(plist) + 1)) + 1.0
                if w == 0.0:
                    continue
                for doc_id, tf in plist.items():
                    # Sublinear TF scaling
                    tf_w = 1.0 + math.log(tf)
                    scores[doc_id] += tf_w * w
            # Top-k
            if not scores:
                return []
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            return ranked[:top_k]

    # ---------- Iteration (used by vectorizer) ----------
    def iter_docs(self) -> Iterable[Tuple[str, Dict[str, int]]]:
        """Yield (doc_id, {term: tf}) for every document.

        Used by the per-shard TF-IDF builder (Part 3).
        Snapshots under the lock, then yields outside to avoid long holds.
        """
        with self._lock:
            # Build a per-doc map: doc_id -> {term: tf}
            per_doc: Dict[str, Dict[str, int]] = defaultdict(dict)
            for term, plist in self._postings.items():
                for doc_id, tf in plist.items():
                    per_doc[doc_id][term] = tf
        for doc_id, tfmap in per_doc.items():
            yield doc_id, tfmap

    def estimated_bytes(self) -> int:
        """Rough memory estimate for stats reporting."""
        with self._lock:
            n = 0
            for term, plist in self._postings.items():
                n += len(term) + 8
                n += len(plist) * 32  # doc_id str + int
            n += len(self._doc_len) * 32
            return n
