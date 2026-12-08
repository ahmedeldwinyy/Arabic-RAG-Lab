"""Candidate fusion and reranking.

Retrieval returns a candidate pool; this module decides the final order. The
reranker is deliberately model-free and explainable: every feature is something
you can point at and defend in an interview.

Features
  dense     cosine similarity from the embedding model
  lexical   BM25 score
  coverage  share of the query's (IDF-weighted) terms that appear in the chunk
  phrase    longest run of consecutive query tokens found in the chunk
  ngram     character 3-gram Jaccard overlap (survives Arabic spelling variants)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .text import char_ngrams, normalize, tokenize

DEFAULT_WEIGHTS = {
    "dense": 0.30, "lexical": 0.20, "coverage": 0.25, "phrase": 0.15, "ngram": 0.10,
}


@dataclass
class Candidate:
    chunk_id: str
    dense: float = 0.0
    lexical: float = 0.0
    fused: float = 0.0
    score: float = 0.0
    features: Dict[str, float] | None = None


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], weights: Sequence[float], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal rank fusion of several ranked id lists."""
    totals: Dict[str, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, chunk_id in enumerate(ranked, start=1):
            totals[chunk_id] = totals.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))


def _min_max(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-9:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _coverage(query_tokens: Sequence[str], chunk_tokens: Sequence[str], idf: Dict[str, float]) -> float:
    if not query_tokens:
        return 0.0
    chunk_set = set(chunk_tokens)
    unique_query = list(dict.fromkeys(query_tokens))
    total = sum(idf.get(t, 1.0) for t in unique_query)
    if total <= 0:
        return 0.0
    hit = sum(idf.get(t, 1.0) for t in unique_query if t in chunk_set)
    return hit / total


def _phrase(query_tokens: Sequence[str], chunk_tokens: Sequence[str]) -> float:
    """Longest consecutive query-token run present in the chunk, normalised."""
    if not query_tokens or not chunk_tokens:
        return 0.0
    best = 0
    n = len(query_tokens)
    for size in range(n, 0, -1):
        for start in range(0, n - size + 1):
            needle = list(query_tokens[start:start + size])
            for i in range(len(chunk_tokens) - size + 1):
                if list(chunk_tokens[i:i + size]) == needle:
                    best = size
                    break
            if best:
                break
        if best:
            break
    return best / n


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def rerank(query: str,
           candidates: Sequence[Candidate],
           chunk_texts: Dict[str, str],
           idf: Dict[str, float],
           weights: Dict[str, float] | None = None,
           level: str = "full") -> List[Candidate]:
    """Score candidates with the weighted feature model and return them sorted."""
    weights = weights or DEFAULT_WEIGHTS
    if not candidates:
        return []
    query_tokens = tokenize(query, level, stem=True)
    query_grams = char_ngrams(normalize(query, level), 3)

    dense_norm = _min_max({c.chunk_id: c.dense for c in candidates})
    lexical_norm = _min_max({c.chunk_id: c.lexical for c in candidates})

    scored: List[Candidate] = []
    for cand in candidates:
        text = chunk_texts.get(cand.chunk_id, "")
        chunk_tokens = tokenize(text, level, stem=True)
        features = {
            "dense": dense_norm.get(cand.chunk_id, 0.0),
            "lexical": lexical_norm.get(cand.chunk_id, 0.0),
            "coverage": _coverage(query_tokens, chunk_tokens, idf),
            "phrase": _phrase(query_tokens, chunk_tokens),
            "ngram": _jaccard(query_grams, char_ngrams(normalize(text, level), 3)),
        }
        score = sum(weights.get(name, 0.0) * value for name, value in features.items())
        scored.append(Candidate(chunk_id=cand.chunk_id, dense=cand.dense, lexical=cand.lexical,
                                fused=cand.fused, score=score, features=features))
    scored.sort(key=lambda c: (-c.score, c.chunk_id))
    return scored
