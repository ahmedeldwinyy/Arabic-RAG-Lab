"""Embedding backends.

Two backends, on purpose:

* ``fastembed``  - a real multilingual sentence-embedding model on CPU
                   (paraphrase-multilingual-MiniLM-L12-v2, 384 dims, ONNX).
                   It has to be downloaded once (~470 MB).
* ``hashing``    - a deterministic feature-hashing embedder with no download,
                   no model file and no API key. Weaker, but it makes the repo
                   run anywhere, and it is what the "offline" numbers use.

``backend="auto"`` tries fastembed and falls back to hashing with a warning, so
a fresh clone always runs.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .text import char_ngrams, normalize, tokenize

_WS_RE = re.compile(r"\s+")


class _EmbeddingCache:
    """Disk cache keyed by text hash, so rebuilding an index is cheap.

    Different configs share most chunk texts (normalization does not change the
    stored chunk text), so the cache turns a full ablation into one slow build
    followed by fast ones.
    """

    def __init__(self, directory: str | None, namespace: str) -> None:
        self.namespace = namespace
        self.path = Path(directory) / f"{namespace}.npz" if directory else None
        self._vectors: Dict[str, np.ndarray] = {}
        if self.path and self.path.exists():
            with np.load(self.path) as data:
                for key in data.files:
                    self._vectors[key] = data[key].astype(np.float32)

    def get(self, text: str) -> np.ndarray | None:
        return self._vectors.get(self._key(text))

    def put(self, text: str, vector: np.ndarray) -> None:
        self._vectors[self._key(text)] = vector.astype(np.float32)

    def flush(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, **self._vectors)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


class BaseEmbedder:
    name = "base"
    dim = 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    @staticmethod
    def _l2(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)


class HashingEmbedder(BaseEmbedder):
    """Deterministic signed feature hashing over word unigrams + char n-grams.

    Deterministic across processes and machines because it uses blake2b rather
    than Python's randomized ``hash``.
    """

    name = "hashing"
    _NGRAMS = (3, 4, 5)

    def __init__(self, dim: int = 512, cache_dir: str | None = None) -> None:
        if dim < 64:
            raise ValueError("dim must be >= 64")
        self.dim = dim
        self._cache = _EmbeddingCache(cache_dir, f"hashing-{dim}")

    def _index(self, feature: str) -> int:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def _features(self, text: str) -> List[str]:
        normalized = normalize(text, "full")
        feats = [f"w:{t}" for t in tokenize(normalized, "full")]
        for n in self._NGRAMS:
            feats.extend(f"c{n}:{g}" for g in char_ngrams(normalized, n))
        return feats

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            cached = self._cache.get(text)
            if cached is not None:
                matrix[row] = cached
                continue
            counts: Dict[str, int] = {}
            for feature in self._features(text):
                counts[feature] = counts.get(feature, 0) + 1
            for feature, count in counts.items():
                idx = self._index(feature)
                sign = 1.0 if feature.encode("utf-8")[0] % 2 == 0 else -1.0
                matrix[row, idx] += sign * (1.0 + np.log(count))
        matrix = self._l2(matrix)
        for row, text in enumerate(texts):
            self._cache.put(text, matrix[row])
        self._cache.flush()
        return matrix


class FastEmbedder(BaseEmbedder):
    """Wrapper around fastembed's ONNX multilingual encoder."""

    name = "fastembed"

    def __init__(self, model: str, batch_size: int = 16, cache_dir: str | None = None,
                 embed_cache_dir: str | None = None) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "fastembed is not installed; run `pip install -r requirements-embeddings.txt` "
                "or use --embedding.backend hashing"
            ) from exc
        self.model_name = model
        self.batch_size = batch_size
        kwargs = {"model_name": model}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)
        probe = next(iter(self._model.embed(["تجربة"])))
        self.dim = int(probe.shape[0])
        self._cache = _EmbeddingCache(embed_cache_dir, f"{model.split('/')[-1]}-{self.dim}")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        missing: List[int] = []
        for row, text in enumerate(texts):
            cached = self._cache.get(text)
            if cached is None:
                missing.append(row)
            else:
                matrix[row] = cached
        if missing:
            fresh = np.asarray(list(self._model.embed([texts[i] for i in missing],
                                                      batch_size=self.batch_size)), dtype=np.float32)
            fresh = self._l2(fresh)
            for position, row in enumerate(missing):
                matrix[row] = fresh[position]
                self._cache.put(texts[row], fresh[position])
            self._cache.flush()
        return self._l2(matrix)


def build_embedder(cfg: Dict[str, object], verbose: bool = True) -> BaseEmbedder:
    backend = str(cfg.get("backend", "auto")).lower()
    cache_root = cfg.get("cache_dir") or "artifacts/_embed_cache"
    if backend == "hashing":
        return HashingEmbedder(dim=int(cfg.get("dim", 512)), cache_dir=str(cache_root))
    if backend in ("auto", "fastembed"):
        try:
            return FastEmbedder(
                model=str(cfg.get("model")),
                batch_size=int(cfg.get("batch_size", 16)),
                cache_dir=None,
                embed_cache_dir=str(cache_root),
            )
        except Exception as exc:  # noqa: BLE001 - any download/import problem
            if backend == "fastembed":
                raise
            if verbose:
                print(f"[embeddings] fastembed unavailable ({type(exc).__name__}: {exc}); "
                      f"falling back to the deterministic hashing embedder", file=sys.stderr)
            return HashingEmbedder(dim=int(cfg.get("dim", 512)), cache_dir=str(cache_root))
    raise ValueError(f"unknown embedding backend: {backend!r}")
