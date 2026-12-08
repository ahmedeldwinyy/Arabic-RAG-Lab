"""BM25 over Arabic tokens (implemented here so the dependency list stays tiny)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .text import tokenize


class BM25:
    def __init__(self, tokenized_docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter] = [Counter(doc) for doc in tokenized_docs]
        self.doc_len = np.asarray([len(doc) for doc in tokenized_docs], dtype=np.float32)
        self.n_docs = len(self.doc_freqs)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        df: Counter = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def idf_of(self, term: str) -> float:
        if term in self.idf:
            return self.idf[term]
        return math.log(1.0 + (self.n_docs + 0.5) / 0.5)  # unseen term: maximum weight

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return out
        for term in query_tokens:
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for i, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avg_len or 1.0))
                out[i] += idf * (tf * (self.k1 + 1)) / denom
        return out

    def top_k(self, query_tokens: Sequence[str], k: int) -> List[Tuple[int, float]]:
        scores = self.scores(query_tokens)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def tokenize_for_lexical(text: str, level: str = "full") -> List[str]:
    return tokenize(text, level, stem=True)
