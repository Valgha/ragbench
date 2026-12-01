"""Documents, chunks and a structure-aware chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ragbench.text import sentences


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str = ""

    @property
    def indexed_text(self) -> str:
        """Titles carry a lot of signal for short passages, so they are indexed with the body."""
        return f"{self.title}\n{self.text}" if self.title else self.text


_HEADING = re.compile(r"^#{1,6}\s+.+$", re.MULTILINE)


def _words(text: str) -> int:
    return len(text.split())


def chunk_document(doc: Document, max_words: int = 220, overlap_sentences: int = 1) -> list[Chunk]:
    """Split on markdown headings first, then pack whole sentences up to ``max_words``.

    Never cutting inside a sentence keeps every chunk quotable, which matters because chunks are
    what the generator cites. ``overlap_sentences`` repeats the tail of one chunk at the start
    of the next so an answer spanning a boundary is still retrievable from either side.
    """
    sections: list[str] = []
    last = 0
    for match in _HEADING.finditer(doc.text):
        if match.start() > last:
            sections.append(doc.text[last : match.start()])
        last = match.start()
    sections.append(doc.text[last:])

    chunks: list[str] = []
    for section in sections:
        buffer: list[str] = []
        for sentence in sentences(" ".join(section.split())):
            if buffer and _words(" ".join([*buffer, sentence])) > max_words:
                chunks.append(" ".join(buffer))
                buffer = buffer[-overlap_sentences:] if overlap_sentences else []
            buffer.append(sentence)
        if buffer:
            chunks.append(" ".join(buffer))

    return [
        Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, text=text, title=doc.title)
        for i, text in enumerate(c for c in chunks if c.strip())
    ]
