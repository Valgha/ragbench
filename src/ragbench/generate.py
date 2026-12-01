"""Grounded answer generation with verifiable citations.

Two generators share one contract (question + retrieved hits -> answer with ``[n]`` citations):

* :class:`LLMGenerator` calls any OpenAI-compatible endpoint (OpenAI, vLLM, or the companion
  ``llm-gateway`` for caching and fallback).
* :class:`ExtractiveGenerator` needs no model: it quotes the best-supported sentences. It is the
  offline/CI fallback and a useful lower bound when evaluating the LLM.

Every answer is then checked by :func:`check_citations`, so a citation the model invented (``[7]``
when only 5 sources were shown) is caught instead of shown to a user.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from ragbench.retriever import Hit
from ragbench.text import analyze, sentences

NOT_FOUND = "I couldn't find this in the indexed documents."
_CITATION = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. Cite every claim with the "
    "source number in square brackets, e.g. [2]. If the sources do not contain the answer, reply "
    f'exactly: "{NOT_FOUND}" Do not use outside knowledge.'
)


@dataclass
class CitationReport:
    cited: list[int] = field(default_factory=list)
    invalid: list[int] = field(default_factory=list)
    uncited_sentences: int = 0
    total_sentences: int = 0

    @property
    def coverage(self) -> float:
        """Share of answer sentences carrying at least one valid citation."""
        if not self.total_sentences:
            return 1.0
        return 1 - self.uncited_sentences / self.total_sentences


@dataclass
class Answer:
    text: str
    citations: CitationReport
    abstained: bool


class Generator(Protocol):
    async def answer(self, question: str, hits: Sequence[Hit]) -> str: ...


def build_prompt(question: str, hits: Sequence[Hit]) -> str:
    sources = "\n\n".join(
        f"[{i}] {h.chunk.title + ': ' if h.chunk.title else ''}{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:"


_TRAILING_CITATIONS = re.compile(r"([.!?])\s*((?:\[\d+\]\s*)+)")


def check_citations(text: str, n_sources: int) -> CitationReport:
    report = CitationReport()
    if text.strip() == NOT_FOUND:
        return report
    # "Claim. [1] Next claim." -> "Claim [1]. Next claim." so the citation stays with its claim.
    text = _TRAILING_CITATIONS.sub(lambda m: f" {m.group(2).strip()}{m.group(1)} ", text)
    for sentence in sentences(text):
        numbers = [int(n) for n in _CITATION.findall(sentence)]
        valid = [n for n in numbers if 1 <= n <= n_sources]
        report.invalid += [n for n in numbers if n not in valid]
        report.cited += [n for n in valid if n not in report.cited]
        report.total_sentences += 1
        if not valid:
            report.uncited_sentences += 1
    return report


async def generate(generator: Generator, question: str, hits: Sequence[Hit]) -> Answer:
    if not hits:
        return Answer(NOT_FOUND, CitationReport(), abstained=True)
    text = (await generator.answer(question, hits)).strip()
    return Answer(text, check_citations(text, len(hits)), abstained=text == NOT_FOUND)


class ExtractiveGenerator:
    def __init__(
        self, max_sentences: int = 3, min_overlap: float = 0.34, relative: float = 0.8
    ) -> None:
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        # Only keep sentences nearly as well supported as the best one; this stops
        # "Berlin is the capital of Germany" from padding an answer about France.
        self.relative = relative

    async def answer(self, question: str, hits: Sequence[Hit]) -> str:
        query_terms = set(analyze(question))
        if not query_terms:
            return NOT_FOUND
        scored: list[tuple[float, int, int, str]] = []
        for source, hit in enumerate(hits, start=1):
            for position, sentence in enumerate(sentences(hit.chunk.text)):
                overlap = len(query_terms & set(analyze(sentence))) / len(query_terms)
                # Prefer high overlap, then higher-ranked sources, then earlier sentences.
                scored.append((overlap, -source, -position, sentence))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < self.min_overlap:
            return NOT_FOUND
        cutoff = max(self.min_overlap, scored[0][0] * self.relative)
        best = [s for s in scored if s[0] >= cutoff][: self.max_sentences]
        return " ".join(_cite(sentence, -source) for _, source, _, sentence in best)


def _cite(sentence: str, source: int) -> str:
    sentence = sentence.rstrip()
    if sentence and sentence[-1] in ".!?":
        return f"{sentence[:-1]} [{source}]{sentence[-1]}"
    return f"{sentence} [{source}]."


class LLMGenerator:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model or os.environ.get("RAGBENCH_LLM_MODEL", "gpt-4o-mini")
        self._client = client or httpx.AsyncClient(
            base_url=base_url
            or os.environ.get("RAGBENCH_LLM_BASE_URL", "https://api.openai.com/v1"),
            headers={
                "Authorization": f"Bearer {api_key or os.environ.get('RAGBENCH_LLM_API_KEY', '')}"
            },
            timeout=60,
        )

    async def answer(self, question: str, hits: Sequence[Hit]) -> str:
        response = await self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(question, hits)},
                ],
            },
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])

    async def aclose(self) -> None:
        await self._client.aclose()
