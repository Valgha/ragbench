from collections.abc import Sequence

import httpx

from ragbench.api import create_app
from ragbench.documents import Chunk
from ragbench.generate import (
    NOT_FOUND,
    ExtractiveGenerator,
    build_prompt,
    check_citations,
    generate,
)
from ragbench.retriever import Hit

HITS = [
    Hit(Chunk("a#0", "a", "Paris is the capital of France. It is on the Seine.", "France"), 1.0, 1),
    Hit(Chunk("b#0", "b", "Berlin is the capital of Germany.", "Germany"), 0.5, 2),
]


def test_prompt_numbers_sources_with_titles() -> None:
    prompt = build_prompt("q?", HITS)
    assert "[1] France: Paris is the capital" in prompt
    assert "[2] Germany: Berlin" in prompt
    assert prompt.endswith("Question: q?\nAnswer:")


def test_citation_checker_flags_invented_and_missing_citations() -> None:
    report = check_citations("Paris is the capital [1]. It has a river [7]. Nice weather.", 2)
    assert report.cited == [1]
    assert report.invalid == [7]
    assert report.total_sentences == 3
    assert report.uncited_sentences == 2
    assert round(report.coverage, 3) == 0.333
    assert check_citations(NOT_FOUND, 2).coverage == 1.0


async def test_extractive_generator_quotes_and_cites_best_sentence() -> None:
    answer = await generate(ExtractiveGenerator(), "What is the capital of France?", HITS)
    assert answer.text == "Paris is the capital of France [1]."
    assert answer.citations.invalid == []
    assert answer.citations.coverage == 1.0
    assert not answer.abstained


def test_citations_after_punctuation_stay_with_their_sentence() -> None:
    report = check_citations("Paris is the capital. [1] Berlin is too. [2]", 2)
    assert report.total_sentences == 2
    assert report.uncited_sentences == 0


async def test_extractive_generator_abstains_without_support() -> None:
    answer = await generate(ExtractiveGenerator(), "How do volcanoes form?", HITS)
    assert answer.abstained and answer.text == NOT_FOUND
    assert (await generate(ExtractiveGenerator(), "anything", [])).abstained


class EchoGenerator:
    async def answer(self, question: str, hits: Sequence[Hit]) -> str:
        return f"Answer from {hits[0].chunk.doc_id} [1] [9]."


async def test_api_ingest_and_query_bm25() -> None:
    app = create_app(use_dense=False, generator=EchoGenerator())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://rag"
    ) as client:
        early = await client.post("/query", json={"question": "capital", "mode": "bm25"})
        assert early.status_code == 409

        docs = [
            {"id": "fr", "title": "France", "text": "Paris is the capital of France."},
            {"id": "de", "title": "Germany", "text": "Berlin is the capital of Germany."},
        ]
        ingested = (await client.post("/documents", json={"documents": docs})).json()
        assert ingested == {"documents": 2, "chunks": 2}

        r = await client.post(
            "/query", json={"question": "capital of Germany", "mode": "bm25", "k": 2}
        )
        body = r.json()
        assert r.status_code == 200
        assert body["sources"][0]["doc_id"] == "de"
        assert body["citations"] == [1] and body["invalid_citations"] == [9]
        assert body["reranked"] is False
        assert set(body["timings_ms"]) == {"retrieval", "generation"}

        dense = await client.post("/query", json={"question": "x", "mode": "hybrid"})
        assert dense.status_code == 400
        assert (await client.get("/healthz")).json()["documents"] == 2
