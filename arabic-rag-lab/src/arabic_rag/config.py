"""Configuration: one JSON file per experiment, deep-merged over defaults."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULTS: Dict[str, Any] = {
    "corpus_dir": "data/corpus",
    "artifacts_dir": "artifacts",
    "index_name": "default",
    "normalization": "full",
    "chunking": {
        "strategy": "structure",
        "max_chars": 520,
        "min_chars": 200,
        "overlap_sentences": 1,
        "prepend_title": True,
    },
    "embedding": {
        "backend": "auto",  # auto | fastembed | hashing
        "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dim": 512,          # hashing backend only
        "batch_size": 16,
        "cache_dir": None,
    },
    "retrieval": {
        "top_k": 5,
        "candidates": 40,
        "hybrid": True,
        "rrf_k": 60,
        "dense_weight": 1.0,
        "lexical_weight": 1.0,
    },
    "rerank": {
        "enabled": True,
        "weights": {
            "dense": 0.30,
            "lexical": 0.20,
            "coverage": 0.25,
            "phrase": 0.15,
            "ngram": 0.10,
        },
    },
    "generation": {
        "backend": "auto",  # auto | ollama | extractive
        "ollama_url": "http://localhost:11434",
        "ollama_model": "qwen2.5:0.5b",
        "max_sentences": 3,
        "timeout_s": 120,
    },
    "eval": {
        "questions": "data/eval/questions.jsonl",
        "k_values": [1, 3, 5, 10],
        "max_answer_chars": 600,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load a config file (if given) and apply dotted-key overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = _deep_merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
    for dotted, value in (overrides or {}).items():
        set_dotted(cfg, dotted, value)
    return cfg


def set_dotted(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def get_dotted(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def corpus_digest(corpus_dir: str) -> str:
    """Hash of the corpus file names and contents, so a changed corpus rebuilds."""
    import hashlib

    root = Path(corpus_dir)
    digest = hashlib.blake2b(digest_size=6)
    if root.is_dir():
        for path in sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def index_fingerprint(cfg: Dict[str, Any]) -> str:
    """Stable short hash of everything that changes the built index."""
    import hashlib

    relevant = {k: cfg[k] for k in ("normalization", "chunking", "embedding") if k in cfg}
    relevant["corpus"] = corpus_digest(str(cfg.get("corpus_dir", "data/corpus")))
    blob = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2b(blob, digest_size=6).hexdigest()
