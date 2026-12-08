"""A small exact-search vector store (numpy, no server, no index files to trust).

For a corpus this size an exact cosine scan over a float32 matrix is both
faster and simpler than an approximate index, and it makes results
reproducible. Swapping in FAISS/Qdrant later only changes this file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.ids: List[str] = []
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids and vectors length mismatch")
        self._matrix = vectors.astype(np.float32) if self._matrix is None \
            else np.vstack([self._matrix, vectors.astype(np.float32)])
        self.ids.extend(ids)

    @property
    def matrix(self) -> np.ndarray:
        if self._matrix is None:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._matrix

    def search(self, query: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        if not self.ids:
            return []
        q = query.astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(q)) or 1.0
        scores = self.matrix @ (q / norm)
        k = min(k, len(self.ids))
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.matrix)
        (directory / "vector_ids.json").write_text(
            json.dumps({"dim": self.dim, "ids": self.ids}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        meta = json.loads((directory / "vector_ids.json").read_text(encoding="utf-8"))
        store = cls(dim=int(meta["dim"]))
        store.ids = list(meta["ids"])
        matrix = np.load(directory / "vectors.npy")
        if matrix.shape[0] != len(store.ids):
            raise ValueError("vector store is inconsistent: ids and matrix disagree")
        store._matrix = matrix.astype(np.float32)
        return store

    def info(self) -> Dict[str, object]:
        return {"vectors": len(self.ids), "dim": self.dim}
