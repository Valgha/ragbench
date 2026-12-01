"""Hybrid retriever: BM25 + dense, fused with Reciprocal Rank Fusion, optionally reranked."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from ragbench.bm25 import BM25Index
from ragbench.documents import Chunk

Mode = Literal["bm25", "dense", "hybrid"]


class _Searchable(Protocol):
    def search(self, query: str, k: int) -> list[tuple[int, float]]: ...


class _Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """RRF (Cormack et al., SIGIR 2009): ``score(d) = Σ 1 / (k + rank_i(d))``.

    Uses only ranks, so BM25 scores (unbounded) and cosine similarities (≤1) can be combined
    without any score normalisation or tuning of mixing weights.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        dense: _Searchable | None = None,
        reranker: _Reranker | None = None,
        bm25: BM25Index | None = None,
        candidates: int = 100,
        rerank_depth: int = 30,
    ) -> None:
        self.chunks = list(chunks)
        self.bm25 = bm25 or BM25Index().fit([c.indexed_text for c in self.chunks])
        self.dense = dense
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_depth = rerank_depth

    def retrieve(
        self, query: str, k: int = 10, mode: Mode = "hybrid", rerank: bool = False
    ) -> list[Hit]:
        if mode != "bm25" and self.dense is None:
            raise ValueError(f"mode {mode!r} needs a dense index (pip install ragbench[dense])")

        if mode == "bm25":
            ranked = self.bm25.search(query, self.candidates)
        elif mode == "dense":
            assert self.dense is not None
            ranked = self.dense.search(query, self.candidates)
        else:
            assert self.dense is not None
            lexical = [i for i, _ in self.bm25.search(query, self.candidates)]
            semantic = [i for i, _ in self.dense.search(query, self.candidates)]
            ranked = reciprocal_rank_fusion([lexical, semantic])[: self.candidates]

        if rerank:
            if self.reranker is None:
                raise ValueError("rerank=True needs a cross-encoder reranker")
            head = ranked[: self.rerank_depth]
            scores = self.reranker.score(query, [self.chunks[i].indexed_text for i, _ in head])
            reranked = sorted(zip((i for i, _ in head), scores, strict=True), key=lambda x: -x[1])
            ranked = reranked + ranked[self.rerank_depth :]

        return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(ranked[:k], start=1)]
