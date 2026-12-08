"""The end-to-end pipeline: load -> chunk -> embed -> index -> retrieve -> answer."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .chunking import Chunk, chunk_corpus, chunk_stats
from .config import index_fingerprint
from .embeddings import build_embedder
from .generate import build_generator
from .lexical import BM25, tokenize_for_lexical
from .loaders import Document, load_corpus
from .rerank import Candidate, rerank, rrf_fuse
from .store import VectorStore
from .text import normalize


@dataclass
class Retrieved:
    chunk: Chunk
    dense: float
    lexical: float
    score: float
    rank: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id,
            "doc_title": self.chunk.doc_title, "rank": self.rank,
            "dense": round(self.dense, 4), "lexical": round(self.lexical, 4),
            "score": round(self.score, 4), "text": self.chunk.text,
        }


@dataclass
class Answer:
    question: str
    text: str
    mode: str
    model: str
    citations: List[str]
    contexts: List[Retrieved] = field(default_factory=list)
    latency_ms: float = 0.0


class RagPipeline:
    def __init__(self, cfg: Dict[str, object], verbose: bool = True) -> None:
        self.cfg = cfg
        self.verbose = verbose
        self.artifacts_dir = Path(str(cfg.get("artifacts_dir", "artifacts"))) / str(cfg.get("index_name", "default"))
        self.fingerprint = index_fingerprint(cfg)
        self.docs: List[Document] = []
        self.chunks: List[Chunk] = []
        self.by_id: Dict[str, Chunk] = {}
        self.store: Optional[VectorStore] = None
        self.bm25: Optional[BM25] = None
        self.embedder = None
        self._generator = None
        self.meta: Dict[str, object] = {}

    # -- build / load ---------------------------------------------------------

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def is_built(self) -> bool:
        return (self.artifacts_dir / "meta.json").exists()

    def build(self, force: bool = False) -> Dict[str, object]:
        if self.is_built() and not force:
            meta = json.loads((self.artifacts_dir / "meta.json").read_text(encoding="utf-8"))
            if meta.get("fingerprint") == self.fingerprint:
                self.load()
                return self.meta
        started = time.time()
        docs = load_corpus(str(self.cfg["corpus_dir"]))
        chunks = chunk_corpus(docs, dict(self.cfg["chunking"]))  # type: ignore[arg-type]
        self._log(f"[ingest] {len(docs)} documents -> {len(chunks)} chunks "
                  f"({chunk_stats(chunks)})")
        embedder = build_embedder(dict(self.cfg["embedding"]))  # type: ignore[arg-type]
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        store = VectorStore(embedder.dim)
        store.add([c.chunk_id for c in chunks], vectors)

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        store.save(self.artifacts_dir)
        with (self.artifacts_dir / "chunks.jsonl").open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        meta = {
            "fingerprint": self.fingerprint,
            "documents": len(docs),
            "chunks": len(chunks),
            "chunk_stats": chunk_stats(chunks),
            "normalization": self.cfg["normalization"],
            "chunking": self.cfg["chunking"],
            "embedding": {"backend": embedder.name, "dim": embedder.dim,
                          "model": getattr(embedder, "model_name", None)},
            "built_in_s": round(time.time() - started, 2),
        }
        (self.artifacts_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.load()
        return self.meta

    def load(self) -> None:
        if not self.is_built():
            raise FileNotFoundError(f"no index at {self.artifacts_dir}; run `ingest` first")
        self.meta = json.loads((self.artifacts_dir / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("fingerprint") != self.fingerprint:
            raise ValueError("index was built with a different configuration; re-run ingest --force")
        self.chunks = []
        with (self.artifacts_dir / "chunks.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.chunks.append(Chunk.from_dict(json.loads(line)))
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.store = VectorStore.load(self.artifacts_dir)
        self._build_lexical()

    def _build_lexical(self) -> None:
        level = str(self.cfg.get("normalization", "full"))
        self.bm25 = BM25([tokenize_for_lexical(c.text, level) for c in self.chunks])

    def _embedder(self):
        if self.embedder is None:
            self.embedder = build_embedder(dict(self.cfg["embedding"]), verbose=self.verbose)  # type: ignore[arg-type]
        return self.embedder

    @property
    def generator(self):
        if self._generator is None:
            idf = self.bm25.idf if self.bm25 else {}
            self._generator = build_generator(dict(self.cfg["generation"]), idf=idf)  # type: ignore[arg-type]
        return self._generator

    # -- retrieval ------------------------------------------------------------

    def search(self, query: str, k: Optional[int] = None) -> List[Retrieved]:
        if self.store is None:
            self.load()
        assert self.store is not None and self.bm25 is not None
        retrieval = dict(self.cfg["retrieval"])  # type: ignore[arg-type]
        level = str(self.cfg.get("normalization", "full"))
        top_k = int(k or retrieval.get("top_k", 5))
        pool = int(retrieval.get("candidates", 40))

        query_vector = self._embedder().embed_query(query)
        dense_hits = self.store.search(query_vector, pool)
        dense = {chunk_id: score for chunk_id, score in dense_hits}
        lexical: Dict[str, float] = {}
        fused_order: List[Tuple[str, float]] = list(dense_hits)
        if retrieval.get("hybrid", True):
            query_tokens = tokenize_for_lexical(query, level)
            lexical_hits = self.bm25.top_k(query_tokens, pool)
            lexical = {self.chunks[i].chunk_id: score for i, score in lexical_hits}
            lexical_order = [self.chunks[i].chunk_id for i, _ in lexical_hits]
            fused_order = rrf_fuse(
                [[cid for cid, _ in dense_hits], lexical_order],
                [float(retrieval.get("dense_weight", 1.0)), float(retrieval.get("lexical_weight", 1.0))],
                int(retrieval.get("rrf_k", 60)),
            )

        candidates = [Candidate(chunk_id=cid, dense=dense.get(cid, 0.0),
                                lexical=lexical.get(cid, 0.0), fused=score)
                      for cid, score in fused_order]

        rerank_cfg = dict(self.cfg["rerank"])  # type: ignore[arg-type]
        if rerank_cfg.get("enabled", True):
            texts = {c.chunk_id: c.text for c in self.chunks}
            scored = rerank(query, candidates, texts, self.bm25.idf,
                            weights=dict(rerank_cfg.get("weights") or {}), level=level)
            ordered = [(c.chunk_id, c.score) for c in scored]
        else:
            ordered = [(c.chunk_id, c.fused) for c in candidates]

        results: List[Retrieved] = []
        for rank, (chunk_id, score) in enumerate(ordered[:top_k], start=1):
            chunk = self.by_id[chunk_id]
            results.append(Retrieved(chunk=chunk, dense=dense.get(chunk_id, 0.0),
                                     lexical=lexical.get(chunk_id, 0.0), score=score, rank=rank))
        return results

    # -- answer ---------------------------------------------------------------

    def ask(self, query: str, k: Optional[int] = None) -> Answer:
        started = time.perf_counter()
        contexts = self.search(query, k=k)
        pairs = [(r.chunk.chunk_id, r.chunk.text) for r in contexts]
        generated = self.generator.generate(query, pairs)
        elapsed = (time.perf_counter() - started) * 1000.0
        return Answer(question=query, text=generated.text, mode=generated.mode,
                      model=generated.model, citations=generated.citations,
                      contexts=contexts, latency_ms=round(elapsed, 1))

    # -- introspection --------------------------------------------------------

    def stats(self) -> Dict[str, object]:
        return dict(self.meta)

    def document_texts(self) -> Dict[str, str]:
        """Full text of each document, rebuilt from its chunks in index order."""
        joined: Dict[str, List[str]] = {}
        for chunk in self.chunks:
            joined.setdefault(chunk.doc_id, []).append(chunk.text)
        return {doc_id: " ".join(parts) for doc_id, parts in joined.items()}

    def normalized_chunks(self) -> List[Tuple[str, str]]:
        level = str(self.cfg.get("normalization", "full"))
        return [(c.chunk_id, normalize(c.text, level)) for c in self.chunks]
