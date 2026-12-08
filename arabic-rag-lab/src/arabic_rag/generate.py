"""Answer generation: a local LLM through Ollama, or a grounded extractive fallback.

The extractive fallback is not a mock: it selects real sentences from the
retrieved passages and cites them. That keeps the demo honest and runnable with
no model, and it gives the evaluation a mode whose grounding is measurable by
construction.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .text import normalize, sentences, tokenize


@dataclass
class GeneratedAnswer:
    text: str
    mode: str                 # "ollama" | "extractive"
    model: str
    citations: List[str] = field(default_factory=list)


PROMPT_TEMPLATE = """أنت مساعد يجيب على أسئلة بالاعتماد على المقاطع التالية فقط.

القواعد:
- استخدم المعلومات الموجودة في المقاطع فقط. إذا لم يكن الجواب موجوداً فاكتب: "لا توجد معلومات كافية في المقاطع المتاحة."
- اذكر رقم المقطع بين قوسين بعد كل جملة، مثل [1].
- أجب بالعربية في ثلاث جمل كحد أقصى، دون مقدمة أو خاتمة.

المقاطع:
{context}

السؤال: {question}

الجواب:"""


def ollama_models(url: str, timeout: float = 3.0) -> List[str]:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [m.get("name", "") for m in payload.get("models", [])]
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return []


class OllamaGenerator:
    mode = "ollama"

    def __init__(self, url: str, model: str, timeout: float = 120.0) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def available(self) -> bool:
        return bool(ollama_models(self.url))

    def generate(self, question: str, contexts: Sequence[Tuple[str, str]]) -> GeneratedAnswer:
        blocks = []
        for i, (_chunk_id, text) in enumerate(contexts, start=1):
            blocks.append(f"[{i}] {normalize(text, 'none')}")
        prompt = PROMPT_TEMPLATE.format(context="\n\n".join(blocks), question=question)
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0.0, "num_predict": 220}}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.url}/api/generate", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = (payload.get("response") or "").strip()
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
        citations = [contexts[i - 1][0] for i in cited if 1 <= i <= len(contexts)]
        return GeneratedAnswer(text=text, mode=self.mode, model=self.model,
                               citations=list(dict.fromkeys(citations)))


class ExtractiveGenerator:
    """Select the best-supported sentences from the retrieved passages."""

    mode = "extractive"

    def __init__(self, max_sentences: int = 3, idf: Dict[str, float] | None = None) -> None:
        self.max_sentences = max_sentences
        self.idf = idf or {}

    def _score(self, sentence: str, query_tokens: Sequence[str], rank: int) -> float:
        tokens = set(tokenize(sentence, "full", stem=True))
        if not tokens:
            return 0.0
        weight = sum(self.idf.get(t, 1.0) for t in dict.fromkeys(query_tokens) if t in tokens)
        length_penalty = 1.0 / (1.0 + abs(len(tokens) - 18) / 18.0)
        rank_bonus = 1.0 / (1.0 + 0.35 * rank)
        return weight * length_penalty * rank_bonus

    def generate(self, question: str, contexts: Sequence[Tuple[str, str]]) -> GeneratedAnswer:
        query_tokens = tokenize(question, "full", stem=True)
        picked: List[Tuple[float, int, str]] = []
        for rank, (chunk_id, text) in enumerate(contexts[:3]):
            for sentence in sentences(text):
                clean = sentence.strip()
                if len(normalize(clean)) < 25:
                    continue
                picked.append((self._score(clean, query_tokens, rank), rank, clean))
        picked.sort(key=lambda item: (-item[0], item[1], item[2]))
        # Overlapping chunks repeat the same sentence; keep the best copy of each.
        chosen: List[Tuple[float, int, str]] = []
        kept_tokens: List[set] = []
        for score, rank, sentence in picked:
            tokens = set(tokenize(sentence, "full", stem=True))
            duplicate = any(
                len(tokens & previous) / max(len(tokens | previous), 1) > 0.7
                for previous in kept_tokens
            )
            if duplicate:
                continue
            chosen.append((score, rank, sentence))
            kept_tokens.append(tokens)
            if len(chosen) == self.max_sentences:
                break
        chosen.sort(key=lambda item: (item[1], -item[0]))
        if not chosen:
            return GeneratedAnswer(
                text="لا توجد معلومات كافية في المقاطع المتاحة.", mode=self.mode,
                model="extractive", citations=[])
        parts = [f"{sentence} [{rank + 1}]" for _score, rank, sentence in chosen]
        citations = list(dict.fromkeys(contexts[rank][0] for _s, rank, _t in chosen))
        return GeneratedAnswer(text=" ".join(parts), mode=self.mode, model="extractive",
                               citations=citations)


def build_generator(cfg: Dict[str, object], idf: Dict[str, float] | None = None):
    """Pick the generation backend: Ollama if it answers, extractive otherwise."""
    backend = str(cfg.get("backend", "auto")).lower()
    max_sentences = int(cfg.get("max_sentences", 3))
    extractive = ExtractiveGenerator(max_sentences=max_sentences, idf=idf)
    if backend == "extractive":
        return extractive
    ollama = OllamaGenerator(str(cfg.get("ollama_url", "http://localhost:11434")),
                             str(cfg.get("ollama_model", "qwen2.5:0.5b")),
                             float(cfg.get("timeout_s", 120)))
    if backend == "ollama":
        return ollama
    return ollama if ollama.available() else extractive
