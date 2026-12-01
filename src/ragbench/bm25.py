"""Okapi BM25 over an inverted index, vectorised with numpy."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ragbench.text import analyze


class BM25Index:
    """BM25 with Lucene's IDF: ``log(1 + (N - df + 0.5) / (df + 0.5))`` (always positive).

    Postings are stored per term as parallel numpy arrays (doc indices, term frequencies), so
    scoring a query is a handful of vectorised scatter-adds instead of a Python loop over
    documents.
    """

    def __init__(self, k1: float = 0.9, b: float = 0.4) -> None:
        # k1=0.9, b=0.4 are Anserini's defaults for BEIR-style corpora.
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._doc_len = np.zeros(0, dtype=np.float32)
        self._idf: dict[str, float] = {}

    def fit(self, texts: Sequence[str]) -> BM25Index:
        lists: dict[str, tuple[list[int], list[int]]] = {}
        lengths = []
        for doc_idx, text in enumerate(texts):
            terms = analyze(text)
            lengths.append(len(terms))
            for term, tf in Counter(terms).items():
                docs, tfs = lists.setdefault(term, ([], []))
                docs.append(doc_idx)
                tfs.append(tf)
        self.n_docs = len(texts)
        self._doc_len = np.asarray(lengths, dtype=np.float32)
        self._postings = {
            t: (np.asarray(d, dtype=np.int32), np.asarray(f, dtype=np.float32))
            for t, (d, f) in lists.items()
        }
        self._idf = {
            t: math.log(1 + (self.n_docs - len(d) + 0.5) / (len(d) + 0.5))
            for t, (d, _) in lists.items()
        }
        return self

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return scores
        avg_len = float(self._doc_len.mean()) or 1.0
        norm = self.k1 * (1 - self.b + self.b * self._doc_len / avg_len)
        for term in set(analyze(query)):
            posting = self._postings.get(term)
            if posting is None:
                continue
            docs, tfs = posting
            scores[docs] += self._idf[term] * tfs * (self.k1 + 1) / (tfs + norm[docs])
        return scores

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.scores(query)
        return top_k(scores, k, positive_only=True)


def top_k(scores: np.ndarray, k: int, positive_only: bool = False) -> list[tuple[int, float]]:
    if scores.size == 0:
        return []
    k = min(k, scores.size)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx if not positive_only or scores[i] > 0]
