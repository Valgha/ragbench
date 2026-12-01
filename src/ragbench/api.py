"""HTTP API: ingest documents, ask questions, get cited answers with retrieval diagnostics."""

# FastAPI resolves annotations at runtime; keep them un-stringified.
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ragbench import __version__
from ragbench.documents import Chunk, Document, chunk_document
from ragbench.generate import ExtractiveGenerator, Generator, LLMGenerator, generate
from ragbench.retriever import HybridRetriever

if TYPE_CHECKING:
    from ragbench.dense import CrossEncoderReranker, DenseIndex


class DocumentIn(BaseModel):
    id: str
    text: str = Field(min_length=1)
    title: str = ""


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=5000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    # Off by default: the benchmark shows the MS MARCO reranker lowers nDCG on SciFact.
    rerank: bool = False


class SourceOut(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[int]
    invalid_citations: list[int]
    citation_coverage: float
    sources: list[SourceOut]
    mode: str
    reranked: bool
    timings_ms: dict[str, float]


class _State:
    def __init__(self, use_dense: bool) -> None:
        self.use_dense = use_dense
        self.documents: dict[str, Document] = {}
        self.retriever: HybridRetriever | None = None
        self.lock = threading.Lock()
        self.reranker: CrossEncoderReranker | None = None
        self._dense: DenseIndex | None = None
        if use_dense:
            from ragbench.dense import CrossEncoderReranker as _Reranker
            from ragbench.dense import DenseIndex as _Dense

            self.reranker = _Reranker()
            self._dense = _Dense()  # loads the embedding model once

    def rebuild(self) -> int:
        chunks: list[Chunk] = [c for d in self.documents.values() for c in chunk_document(d)]
        dense = self._dense.fit([c.indexed_text for c in chunks]) if self._dense else None
        # Swap in the new retriever atomically; in-flight queries keep the old one.
        self.retriever = HybridRetriever(chunks, dense=dense, reranker=self.reranker)
        return len(chunks)


def _default_generator() -> Generator:
    if os.environ.get("RAGBENCH_LLM_API_KEY"):
        return LLMGenerator()
    return ExtractiveGenerator()


def create_app(
    use_dense: bool | None = None,
    generator: Generator | None = None,
    preload: Path | None = None,
) -> FastAPI:
    if use_dense is None:
        use_dense = os.environ.get("RAGBENCH_DENSE", "1") == "1"
    state = _State(use_dense)
    gen = generator or _default_generator()
    app = FastAPI(title="RAGBench", version=__version__)

    if preload is not None:
        import json

        with preload.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                state.documents[row["id"]] = Document(row["id"], row["text"], row.get("title", ""))
        state.rebuild()

    @app.post("/documents")
    def ingest(req: IngestRequest) -> dict[str, int]:
        with state.lock:
            for d in req.documents:
                state.documents[d.id] = Document(d.id, d.text, d.title)
            chunks = state.rebuild()
        return {"documents": len(state.documents), "chunks": chunks}

    @app.post("/query")
    async def query(req: QueryRequest) -> QueryResponse:
        retriever = state.retriever
        if retriever is None:
            raise HTTPException(409, "no documents ingested yet")
        if req.mode != "bm25" and not state.use_dense:
            raise HTTPException(400, "dense retrieval disabled on this server; use mode=bm25")
        rerank = req.rerank and state.reranker is not None
        t0 = time.perf_counter()
        hits = retriever.retrieve(req.question, k=req.k, mode=req.mode, rerank=rerank)
        t1 = time.perf_counter()
        answer = await generate(gen, req.question, hits)
        t2 = time.perf_counter()
        return QueryResponse(
            answer=answer.text,
            abstained=answer.abstained,
            citations=answer.citations.cited,
            invalid_citations=answer.citations.invalid,
            citation_coverage=round(answer.citations.coverage, 3),
            sources=[
                SourceOut(
                    n=i,
                    chunk_id=h.chunk.id,
                    doc_id=h.chunk.doc_id,
                    title=h.chunk.title,
                    text=h.chunk.text,
                    score=round(h.score, 4),
                )
                for i, h in enumerate(hits, start=1)
            ],
            mode=req.mode,
            reranked=rerank,
            timings_ms={
                "retrieval": round((t1 - t0) * 1000, 1),
                "generation": round((t2 - t1) * 1000, 1),
            },
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {"status": "ok", "documents": len(state.documents), "dense": state.use_dense}

    return app
