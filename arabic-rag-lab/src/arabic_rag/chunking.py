"""Chunking strategies.

Two strategies ship here:

* ``fixed``      - a naive fixed-size character window. This is the baseline a
                   lot of RAG demos use, and it cuts sentences in half.
* ``structure``  - sentence/paragraph aware packing with overlap, and an
                   optional document-title prefix on the text that gets
                   embedded (the stored text stays raw, so citations are clean).

Both take the same ``max_chars`` budget so the comparison isolates the
strategy rather than the chunk size.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .text import is_heading, normalize, split_sentences


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    start: int
    end: int
    index: int
    strategy: str
    embed_text: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "chunk_id": self.chunk_id, "doc_id": self.doc_id, "doc_title": self.doc_title,
            "text": self.text, "start": self.start, "end": self.end, "index": self.index,
            "strategy": self.strategy, "embed_text": self.embed_text,
        }

    @classmethod
    def from_dict(cls, row: Dict[str, object]) -> "Chunk":
        return cls(**row)  # type: ignore[arg-type]


def _chunk_id(doc_id: str, index: int, text: str) -> str:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()
    return f"{doc_id}#{index:03d}-{digest}"


class FixedWindowChunker:
    """Fixed character windows, snapped to a space, no overlap by default."""

    name = "fixed"

    def __init__(self, max_chars: int = 520, overlap: int = 0) -> None:
        if max_chars < 50:
            raise ValueError("max_chars must be >= 50")
        if not 0 <= overlap < max_chars:
            raise ValueError("overlap must be in [0, max_chars)")
        self.max_chars = max_chars
        self.overlap = overlap

    def split(self, doc_id: str, title: str, text: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        step = self.max_chars - self.overlap
        start = 0
        index = 0
        while start < len(text):
            end = min(start + self.max_chars, len(text))
            if end < len(text):
                space = text.rfind(" ", start + self.max_chars // 2, end)
                if space > start:
                    end = space
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(
                    chunk_id=_chunk_id(doc_id, index, piece), doc_id=doc_id, doc_title=title,
                    text=piece, start=start, end=end, index=index, strategy=self.name,
                    embed_text=piece,
                ))
                index += 1
            if end >= len(text):
                break
            start = max(end - self.overlap, start + 1)
        return chunks


class StructureAwareChunker:
    """Sentence-aware packing that never splits a sentence unless it must."""

    name = "structure"

    def __init__(self, max_chars: int = 520, min_chars: int = 200,
                 overlap_sentences: int = 1, prepend_title: bool = True) -> None:
        if max_chars < 50:
            raise ValueError("max_chars must be >= 50")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.max_chars = max_chars
        self.min_chars = max(0, min(min_chars, max_chars))
        self.overlap_sentences = overlap_sentences
        self.prepend_title = prepend_title

    def _units(self, text: str) -> List[tuple[int, int]]:
        """Sentence spans, with headings glued onto the sentence that follows."""
        spans = split_sentences(text)
        merged: List[tuple[int, int]] = []
        pending: tuple[int, int] | None = None
        for start, end in spans:
            piece = text[start:end]
            if pending is not None:
                start = pending[0]
                pending = None
            if is_heading(piece):
                pending = (start, end)
                continue
            merged.append((start, end))
        if pending is not None:
            merged.append(pending)
        return merged

    def split(self, doc_id: str, title: str, text: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        index = 0
        window: List[tuple[int, int]] = []

        def flush() -> None:
            nonlocal index, window
            if not window:
                return
            start, end = window[0][0], window[-1][1]
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(
                    chunk_id=_chunk_id(doc_id, index, piece), doc_id=doc_id, doc_title=title,
                    text=piece, start=start, end=end, index=index, strategy=self.name,
                    embed_text=f"{title}\n{piece}" if self.prepend_title else piece,
                ))
                index += 1
            window = []

        for start, end in self._units(text):
            unit = text[start:end]
            if len(unit) > self.max_chars:
                # A single huge sentence: emit what we have, then hard-split it.
                flush()
                cursor = start
                while cursor < end:
                    stop = min(cursor + self.max_chars, end)
                    if stop < end:
                        space = text.rfind(" ", cursor + self.max_chars // 2, stop)
                        if space > cursor:
                            stop = space
                    piece = text[cursor:stop].strip()
                    if piece:
                        chunks.append(Chunk(
                            chunk_id=_chunk_id(doc_id, index, piece), doc_id=doc_id,
                            doc_title=title, text=piece, start=cursor, end=stop, index=index,
                            strategy=self.name,
                            embed_text=f"{title}\n{piece}" if self.prepend_title else piece,
                        ))
                        index += 1
                    cursor = stop
                continue
            current_len = (window[-1][1] - window[0][0]) if window else 0
            if window and current_len + len(unit) > self.max_chars:
                flush()
                # carry the tail of the previous chunk for context continuity,
                # dropping carry sentences until the incoming sentence fits
                if self.overlap_sentences and chunks:
                    previous = chunks[-1]
                    tail_spans = split_sentences(text[previous.start:previous.end])
                    carry = tail_spans[-self.overlap_sentences:]
                    while carry and (carry[-1][1] - carry[0][0]) + len(unit) > self.max_chars:
                        carry = carry[1:]
                    window = [(previous.start + s, previous.start + e) for s, e in carry]
            window.append((start, end))
        flush()
        return chunks


def build_chunker(cfg: Dict[str, object]):
    """Instantiate a chunker from a config block."""
    strategy = str(cfg.get("strategy", "structure"))
    max_chars = int(cfg.get("max_chars", 520))
    if strategy == "fixed":
        return FixedWindowChunker(max_chars=max_chars, overlap=int(cfg.get("overlap_chars", 0)))
    if strategy == "structure":
        return StructureAwareChunker(
            max_chars=max_chars,
            min_chars=int(cfg.get("min_chars", 200)),
            overlap_sentences=int(cfg.get("overlap_sentences", 1)),
            prepend_title=bool(cfg.get("prepend_title", True)),
        )
    raise ValueError(f"unknown chunking strategy: {strategy!r}")


def chunk_corpus(docs: Sequence, cfg: Dict[str, object]) -> List[Chunk]:
    chunker = build_chunker(cfg)
    out: List[Chunk] = []
    for doc in docs:
        out.extend(chunker.split(doc.doc_id, doc.title, doc.text))
    if not out:
        raise ValueError("chunking produced no chunks")
    return out


def chunk_stats(chunks: Sequence[Chunk]) -> Dict[str, float]:
    lengths = [len(normalize(c.text)) for c in chunks]
    return {
        "chunks": len(chunks),
        "mean_chars": round(sum(lengths) / len(lengths), 1),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
    }
