"""Dense retrieval with ONNX sentence embeddings (fastembed, no PyTorch)."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np

from ragbench.bm25 import top_k

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class DenseIndex:
    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, batch_size: int = 32) -> None:
        from fastembed import TextEmbedding  # optional dependency: pip install ragbench[dense]

        self.model_name = model_name
        self._model: Any = TextEmbedding(model_name)
        self._batch_size = batch_size
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def fit(self, texts: Sequence[str]) -> DenseIndex:
        """Return a *new* index over ``texts`` that shares this one's loaded model.

        Never mutating in place means a reader holding the previous index keeps a consistent
        (chunks, matrix) pair while a re-index happens.
        """
        vectors = list(self._model.passage_embed(list(texts), batch_size=self._batch_size))
        fitted = copy.copy(self)
        fitted._matrix = _normalise(np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1))
        return fitted

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix

    def with_matrix(self, matrix: np.ndarray) -> DenseIndex:
        """Reuse precomputed passage vectors (e.g. cached on disk) with this index's model."""
        fitted = copy.copy(self)
        fitted._matrix = _normalise(matrix.astype(np.float32))
        return fitted

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        return _normalise(
            np.asarray(list(self._model.query_embed(list(queries))), dtype=np.float32)
        )

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        result: np.ndarray = self._matrix @ query_vector
        return result

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return top_k(self.scores(self.embed_queries([query])[0]), k)


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly: slower than bi-encoders, much more precise."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model: Any = TextCrossEncoder(model_name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(passages))]


def _normalise(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out: np.ndarray = rows / norms
    return out
