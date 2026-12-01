import math

import pytest

from ragbench.bm25 import BM25Index, top_k
from ragbench.documents import Chunk, Document, chunk_document
from ragbench.eval.metrics import dedupe_docs, mrr_at_k, ndcg_at_k, recall_at_k
from ragbench.retriever import HybridRetriever, reciprocal_rank_fusion
from ragbench.text import analyze

DOCS = [
    "The cat sat on the mat.",
    "Dogs and cats are common household pets.",
    "Quantum computing uses qubits instead of bits.",
]


def test_analyzer_stems_and_drops_stopwords() -> None:
    assert analyze("The Cats are RUNNING quickly!") == ["cat", "run", "quick"]


def test_bm25_matches_hand_computed_score() -> None:
    index = BM25Index(k1=1.2, b=0.75).fit(DOCS)
    # term "cat": df=2, N=3 → idf = ln(1 + (3-2+0.5)/(2+0.5))
    idf = math.log(1 + 1.5 / 2.5)
    lengths = [len(analyze(d)) for d in DOCS]
    avg = sum(lengths) / 3
    expected = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * lengths[0] / avg))
    assert index.scores("cat")[0] == pytest.approx(expected, rel=1e-5)
    assert index.scores("cat")[2] == 0


def test_bm25_ranking_and_no_match() -> None:
    index = BM25Index().fit(DOCS)
    assert [i for i, _ in index.search("qubits computing", 3)] == [2]
    assert index.search("giraffe", 3) == []


def test_top_k_is_sorted_and_bounded() -> None:
    import numpy as np

    assert top_k(np.array([0.1, 0.9, 0.5]), 2) == [(1, pytest.approx(0.9)), (2, pytest.approx(0.5))]
    assert len(top_k(np.array([1.0]), 10)) == 1


def test_rrf_rewards_agreement_between_rankers() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    order = [doc for doc, _ in fused]
    assert order[0] == 1  # ranks 1 and 2 beats ranks 3 and 1 (1/61+1/62 > 1/63+1/61)
    assert set(order) == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


class FakeDense:
    def __init__(self, order: list[int]) -> None:
        self.order = order

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return [(i, 1.0 - n / 10) for n, i in enumerate(self.order[:k])]


class ReverseReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(i) for i in range(len(passages))]  # last passage scores highest


def test_hybrid_and_rerank_paths() -> None:
    chunks = [Chunk(id=str(i), doc_id=str(i), text=t) for i, t in enumerate(DOCS)]
    retriever = HybridRetriever(chunks, dense=FakeDense([1, 0, 2]), reranker=ReverseReranker())
    hybrid = retriever.retrieve("cat", k=3, mode="hybrid")
    assert {h.chunk.id for h in hybrid} == {"0", "1", "2"}
    assert [h.rank for h in hybrid] == [1, 2, 3]
    reranked = retriever.retrieve("cat", k=3, mode="hybrid", rerank=True)
    assert [h.chunk.id for h in reranked] == [h.chunk.id for h in reversed(hybrid)]

    with pytest.raises(ValueError):
        HybridRetriever(chunks).retrieve("cat", mode="dense")


def test_chunker_respects_sentences_headings_and_overlap() -> None:
    body = " ".join(f"Sentence number {i} has five words." for i in range(30))
    doc = Document("d", f"# Intro\nShort intro.\n# Details\n{body}", title="T")
    chunks = chunk_document(doc, max_words=40, overlap_sentences=1)
    assert chunks[0].text.startswith("# Intro")
    assert all(c.text.rstrip().endswith(".") for c in chunks)  # never cut mid-sentence
    assert all(len(c.text.split()) <= 45 for c in chunks)
    last_of_first = chunks[1].text.split(". ")[-1]
    assert chunks[2].text.startswith(last_of_first.rstrip("."))  # overlap carried forward
    assert [c.id for c in chunks[:2]] == ["d#0", "d#1"]


def test_ir_metrics() -> None:
    qrels = {"a": 1, "c": 2}
    ranked = ["b", "a", "c"]
    dcg = 1 / math.log2(3) + 2 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranked, qrels, 10) == pytest.approx(dcg / idcg)
    assert recall_at_k(ranked, qrels, 2) == 0.5
    assert mrr_at_k(ranked, qrels, 10) == 0.5
    assert mrr_at_k(["x"], qrels, 10) == 0.0
    assert dedupe_docs(["a", "b", "a", "c"]) == ["a", "b", "c"]
