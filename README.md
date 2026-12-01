# RAGBench

[![CI](https://github.com/Valgha/ragbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Valgha/ragbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![mypy](https://img.shields.io/badge/mypy-strict-brightgreen)

**Hybrid retrieval-augmented generation, measured.** BM25 + dense embeddings fused with Reciprocal Rank
Fusion, cross-encoder reranking, and answers whose citations are machine-checked. Every retrieval
configuration is benchmarked on a public dataset with human relevance judgements, and CI fails if a change
makes retrieval worse.

**Live demo:** [ragbench-uk62.onrender.com](https://ragbench-uk62.onrender.com) (ask questions about retrieval; free tier, so the first request after idle takes ~30-60 s to wake up)

## Results: BEIR SciFact (5,183 docs, 300 queries)

| Method | nDCG@10 | Recall@100 | MRR@10 | p50 latency (CPU) |
|---|---|---|---|---|
| BM25 (from scratch) | 0.683 | 0.922 | 0.648 | 0.7 ms |
| Dense (bge-small-en-v1.5, ONNX) | 0.720 | 0.953 | 0.685 | 19 ms |
| **Hybrid (BM25 + dense, RRF)** | **0.733** | **0.965** | **0.702** | **21 ms** |
| BM25 + cross-encoder rerank (top 30) | 0.689 | 0.922 | 0.659 | 4.7 s |
| Hybrid + cross-encoder rerank (top 30) | 0.699 | 0.965 | 0.666 | 3.9 s |

**What the numbers say**

- **Hybrid wins.** Fusing lexical and dense rankings with RRF beats either one alone (+0.050 over BM25,
  +0.013 over dense) for about 1 ms more than dense retrieval, with no score normalisation or weight tuning.
- **The off-the-shelf reranker hurts here.** It adds only +0.006 to BM25 and *lowers* hybrid from 0.733 to
  0.699, at ~200x the latency on CPU. `ms-marco-MiniLM` was trained on web search queries; SciFact queries are
  scientific claims. Catching that domain gap before shipping a reranker is the point of having an evaluation
  harness, which is why the API defaults to hybrid retrieval **without** reranking.

Full report: [results/scifact.md](results/scifact.md). Reproduce with
`uv run python -m ragbench.eval.run --dataset scifact` (CPU only; embedding the corpus is slow on a laptop, but cached after the first run).

**Sanity check:** the BEIR paper reports 0.665 nDCG@10 for Elasticsearch BM25 on SciFact. This from-scratch
BM25 (numpy inverted index, Snowball stemming, Anserini-style k1=0.9/b=0.4) scores 0.683, so the evaluation
harness reproduces the published baseline.

## Architecture

```mermaid
flowchart LR
    D[Documents] --> C[Chunker<br/>headings → whole sentences<br/>+1-sentence overlap]
    C --> B[(BM25<br/>inverted index)]
    C --> E[(Dense index<br/>bge-small, ONNX)]
    Q[Question] --> B & E
    B -->|top 100| F[Reciprocal Rank Fusion]
    E -->|top 100| F
    F -->|top k| G[Generator<br/>numbered sources]
    F -.->|optional, top 30| X[Cross-encoder<br/>reranker] -.-> G
    G --> V[Citation checker<br/>invalid / uncited sentences]
    V --> A[Answer + sources<br/>+ grounding score]
```

| Component | Choice | Why |
|---|---|---|
| Lexical | BM25, own implementation | Exact terms, identifiers and rare names; no training; ~0.4 ms/query |
| Dense | `BAAI/bge-small-en-v1.5` via fastembed (ONNX) | Paraphrase matching; no PyTorch in the image |
| Fusion | Reciprocal Rank Fusion, k=60 | Rank-based, so BM25 scores and cosines merge without normalisation or weight tuning |
| Rerank (optional, off by default) | `ms-marco-MiniLM-L-6-v2` cross-encoder over the top 30 | Benchmarked: hurts on SciFact (domain shift), so opt-in per request |
| Generation | Any OpenAI-compatible API, or an extractive fallback | Works offline and in CI; plug in [llm-gateway](https://github.com/Valgha/llm-gateway) for caching and fallback |
| Grounding | Citation checker | Flags citations to sources that weren't shown and sentences with no citation |

## Try it

Try the [live demo](https://ragbench-uk62.onrender.com), or deploy your own: [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Valgha/ragbench)
deploys the Q&A demo (cited answers over a small corpus of retrieval explainers) on Render's free tier.

## API

```bash
uv sync --extra dense
RAGBENCH_PRELOAD=examples/corpus.jsonl uv run uvicorn ragbench.server:app --port 8000
```

```bash
curl -s localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"Why can dense retrieval miss product codes?","k":4}'
```

```json
{
  "answer": "Dense models can miss exact identifiers like product codes, error numbers or rare names, which lexical retrieval handles well [1].",
  "abstained": false,
  "citations": [1],
  "invalid_citations": [],
  "citation_coverage": 1.0,
  "sources": [{"n": 1, "doc_id": "dense", "title": "Dense retrieval", "score": 6.41, "...": "..."}],
  "mode": "hybrid",
  "reranked": false,
  "timings_ms": {"retrieval": 41.0, "generation": 0.7}
}
```

Questions the corpus can't answer get `"abstained": true` and a fixed refusal sentence instead of a guess.

| Endpoint | |
|---|---|
| `POST /documents` | Ingest `{documents: [{id, title, text}]}`; chunks and re-indexes (copy-on-write, so queries in flight stay consistent) |
| `POST /query` | `{question, k, mode: bm25\|dense\|hybrid, rerank}` → answer, citations, sources, timings |
| `GET /healthz` | Status and document count |

Set `RAGBENCH_LLM_API_KEY` (and optionally `RAGBENCH_LLM_BASE_URL`, `RAGBENCH_LLM_MODEL`) to generate with an
LLM. Without a key, the extractive generator quotes the best-supported sentences with citations.

## Design notes

- **Measure before tuning.** Every retriever option is one flag in `ragbench.eval.run`, so a change is
  evaluated on 300 judged queries rather than a few hand-picked examples.
- **CI as a quality gate.** Every push re-evaluates BM25 on SciFact and fails if nDCG@10 drops below 0.67;
  a weekly workflow re-embeds the corpus and fails if hybrid fusion stops beating both single retrievers.
- **Chunk on sentence boundaries.** Chunks are what get cited, so they must be quotable; a one-sentence
  overlap keeps answers that span a boundary retrievable.
- **Citations are verified, not trusted.** A model can cite `[7]` when five sources were shown or leave a
  claim uncited; both are reported per answer (`invalid_citations`, `citation_coverage`).

## Development

```bash
uv sync --extra dense --extra eval
uv run pytest            # BM25 vs a hand-computed score, IR metrics, RRF, chunking, citations, API
uv run ruff check . && uv run mypy src
```

## License

MIT
