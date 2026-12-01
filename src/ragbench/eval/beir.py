"""Load BEIR datasets from the official BEIR mirror on the Hugging Face Hub.

Each dataset lives in two repos: ``BeIR/<name>`` (corpus + queries as Parquet) and
``BeIR/<name>-qrels`` (relevance judgements as TSV). Files are cached under ``data/<name>``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import httpx

from ragbench.documents import Document

HUB = "https://huggingface.co"


@dataclass
class BeirDataset:
    name: str
    corpus: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def _fetch(client: httpx.Client, url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with tmp.open("wb") as fh:
            for block in response.iter_bytes():
                fh.write(block)
    tmp.replace(dest)


def _parquet_url(client: httpx.Client, repo: str, folder: str) -> str:
    listing = client.get(f"{HUB}/api/datasets/{repo}/tree/main/{folder}")
    listing.raise_for_status()
    files = [f["path"] for f in listing.json() if f["path"].endswith(".parquet")]
    if len(files) != 1:
        raise RuntimeError(f"expected one parquet file in {repo}/{folder}, found {files}")
    return f"{HUB}/datasets/{repo}/resolve/main/{files[0]}"


def download(name: str, root: Path, split: str) -> Path:
    target = root / name
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for folder in ("corpus", "queries"):
            dest = target / f"{folder}.parquet"
            if not dest.exists():
                _fetch(client, _parquet_url(client, f"BeIR/{name}", folder), dest)
        _fetch(
            client,
            f"{HUB}/datasets/BeIR/{name}-qrels/resolve/main/{split}.tsv",
            target / f"qrels-{split}.tsv",
        )
    return target


def _rows(path: Path) -> list[dict[str, str]]:
    import pyarrow.parquet as pq  # eval-only dependency

    return [{k: str(v) for k, v in row.items()} for row in pq.read_table(path).to_pylist()]


def load(name: str, root: Path = Path("data"), split: str = "test") -> BeirDataset:
    path = download(name, root, split)
    corpus = [
        Document(id=row["_id"], text=row["text"], title=row.get("title", ""))
        for row in _rows(path / "corpus.parquet")
    ]

    qrels: dict[str, dict[str, int]] = {}
    with (path / f"qrels-{split}.tsv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)  # header
        for query_id, doc_id, score in reader:
            qrels.setdefault(query_id, {})[doc_id] = int(score)

    queries = {
        row["_id"]: row["text"] for row in _rows(path / "queries.parquet") if row["_id"] in qrels
    }
    return BeirDataset(name, corpus, queries, qrels)
