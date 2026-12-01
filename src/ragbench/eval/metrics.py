"""Standard IR metrics (definitions match ``pytrec_eval`` / BEIR)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Normalised DCG with graded relevance and the ``rel / log2(rank + 1)`` gain."""
    dcg = sum(
        qrels.get(doc, 0) / math.log2(rank + 1) for rank, doc in enumerate(ranked[:k], start=1)
    )
    ideal = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    relevant = {d for d, r in qrels.items() if r > 0}
    return len(relevant.intersection(ranked[:k])) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    for rank, doc in enumerate(ranked[:k], start=1):
        if qrels.get(doc, 0) > 0:
            return 1.0 / rank
    return 0.0


def dedupe_docs(chunk_doc_ids: Sequence[str]) -> list[str]:
    """Chunk ranking → document ranking (first occurrence wins); BEIR scores documents."""
    seen: set[str] = set()
    out = []
    for doc in chunk_doc_ids:
        if doc not in seen:
            seen.add(doc)
            out.append(doc)
    return out
