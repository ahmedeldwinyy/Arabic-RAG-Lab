"""Retrieval and answer evaluation.

Everything here is computed from committed data: the question set in
``data/eval/questions.jsonl`` and the corpus. Re-run ``arabic-rag eval`` (or
``ablate``) to regenerate the numbers in the README.

Metrics
  hit@k        share of questions whose gold document appears in the top k
  mrr@10       mean reciprocal rank of the first chunk from the gold document
  evidence@k   share of questions where a retrieved chunk actually contains the
               gold answer string (a stricter, chunk-level check than hit@k)
  answer_acc   share of answers that contain the gold answer string
  ags          answer grounding score: share of the answer's content tokens that
               occur in the passages the answer cites. Extractive answers are
               verbatim, so their AGS is 1.0 by construction; the number is
               meaningful for the LLM mode.
  cite_rate    share of answer sentences that carry a [n] citation marker
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence

from .pipeline import RagPipeline
from .text import normalize, sentences, tokenize

STOPWORDS = {
    "من", "في", "على", "الى", "عن", "هو", "هي", "ما", "ماذا", "متي", "اين", "كم",
    "التي", "الذي", "كان", "كانت", "تم", "مع", "او", "ان", "هذا", "هذه", "ذلك",
    "بين", "بعد", "قبل", "كل", "اي", "هل", "و", "لا", "ثم", "قد",
}


def load_questions(path: str | Path) -> List[Dict[str, object]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_questions(questions: Sequence[Dict[str, object]], doc_ids: Sequence[str],
                       doc_texts: Dict[str, str], level: str = "full") -> List[str]:
    """Return a list of problems: missing docs or gold answers not in their doc."""
    problems: List[str] = []
    known = set(doc_ids)
    for row in questions:
        qid = row.get("qid", "?")
        gold_doc = str(row.get("gold_doc", ""))
        gold = str(row.get("gold_answer", ""))
        if gold_doc not in known:
            problems.append(f"{qid}: gold_doc {gold_doc!r} is not in the corpus")
            continue
        if normalize(gold, level) not in normalize(doc_texts[gold_doc], level):
            problems.append(f"{qid}: gold_answer not found verbatim in {gold_doc}")
    return problems


def _content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text, "full", stem=True) if t not in STOPWORDS]


def answer_grounding(answer_text: str, cited_texts: Sequence[str]) -> float:
    tokens = _content_tokens(answer_text)
    if not tokens:
        return 0.0
    support = set()
    for text in cited_texts:
        support.update(_content_tokens(text))
    if not support:
        return 0.0
    return sum(1 for t in tokens if t in support) / len(tokens)


def citation_rate(answer_text: str) -> float:
    parts = [s for s in sentences(answer_text) if s.strip()]
    if not parts:
        return 0.0
    cited = sum(1 for s in parts if "[" in s and "]" in s)
    return cited / len(parts)


def evaluate(pipeline: RagPipeline, questions: Sequence[Dict[str, object]],
             k_values: Sequence[int] = (1, 3, 5, 10),
             max_answer_chars: int = 600) -> Dict[str, object]:
    level = str(pipeline.cfg.get("normalization", "full"))
    top_k = max(k_values)
    rows: List[Dict[str, object]] = []
    latencies: List[float] = []
    for row in questions:
        qid = str(row["qid"])
        question = str(row["question"])
        gold_doc = str(row["gold_doc"])
        gold_answer = str(row["gold_answer"])
        gold_norm = normalize(gold_answer, level)

        started = time.perf_counter()
        answer = pipeline.ask(question, k=top_k)
        latencies.append((time.perf_counter() - started) * 1000.0)

        docs = [r.chunk.doc_id for r in answer.contexts]
        evidence_hits = [gold_norm in normalize(r.chunk.text, level) for r in answer.contexts]
        first_relevant = next((i + 1 for i, doc in enumerate(docs) if doc == gold_doc), None)
        answer_norm = normalize(answer.text, level)[: max_answer_chars * 4]
        cited_ids = set(answer.citations)
        cited_texts = [r.chunk.text for r in answer.contexts if r.chunk.chunk_id in cited_ids]
        if not cited_texts:  # no explicit citation: fall back to what was retrieved
            cited_texts = [r.chunk.text for r in answer.contexts[:3]]

        record: Dict[str, object] = {
            "qid": qid, "question": question, "gold_doc": gold_doc,
            "retrieved_docs": docs,
            "first_relevant_rank": first_relevant,
            "evidence_rank": next((i + 1 for i, hit in enumerate(evidence_hits) if hit), None),
            "answer": answer.text[:max_answer_chars],
            "mode": answer.mode,
            "answer_contains_gold": gold_norm in answer_norm,
            "ags": round(answer_grounding(answer.text, cited_texts), 4),
            "cite_rate": round(citation_rate(answer.text), 4),
            "latency_ms": round(answer.latency_ms, 1),
        }
        for k in k_values:
            record[f"hit@{k}"] = gold_doc in docs[:k]
            record[f"evidence@{k}"] = any(evidence_hits[:k])
        rows.append(record)

    total = len(rows) or 1
    aggregate: Dict[str, object] = {"questions": len(rows)}
    for k in k_values:
        aggregate[f"hit@{k}"] = round(sum(1 for r in rows if r[f"hit@{k}"]) / total, 4)
        aggregate[f"evidence@{k}"] = round(sum(1 for r in rows if r[f"evidence@{k}"]) / total, 4)
    aggregate["mrr@10"] = round(
        sum((1.0 / r["first_relevant_rank"]) for r in rows
            if r["first_relevant_rank"] and r["first_relevant_rank"] <= 10) / total, 4)
    aggregate["answer_acc"] = round(sum(1 for r in rows if r["answer_contains_gold"]) / total, 4)
    aggregate["ags"] = round(statistics.fmean([float(r["ags"]) for r in rows]), 4)
    aggregate["cite_rate"] = round(statistics.fmean([float(r["cite_rate"]) for r in rows]), 4)
    aggregate["latency_ms_median"] = round(statistics.median(latencies), 1)
    aggregate["mode"] = rows[0]["mode"] if rows else "n/a"
    return {"aggregate": aggregate, "rows": rows}


def format_table(results: Sequence[Dict[str, object]]) -> str:
    """Render aggregate rows as a markdown table."""
    headers = ["config", "hit@1", "hit@5", "mrr@10", "evidence@5", "answer_acc", "ags", "ms/query"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for item in results:
        agg = item["aggregate"]  # type: ignore[index]
        lines.append("| " + " | ".join([
            str(item["name"]),  # type: ignore[index]
            f"{agg['hit@1']:.3f}", f"{agg['hit@5']:.3f}", f"{agg['mrr@10']:.3f}",
            f"{agg['evidence@5']:.3f}", f"{agg['answer_acc']:.3f}", f"{agg['ags']:.3f}",
            f"{agg['latency_ms_median']:.0f}",
        ]) + " |")
    return "\n".join(lines)


def ablate(preset_paths: Sequence[Path], questions_path: str, artifacts_dir: str = "artifacts",
           k_values: Sequence[int] = (1, 3, 5, 10)) -> Dict[str, object]:
    """Run the same question set through several configs and collect the tables."""
    from .config import load_config

    questions = load_questions(questions_path)
    results = []
    for path in preset_paths:
        cfg = load_config(str(path))
        cfg["artifacts_dir"] = artifacts_dir
        pipeline = RagPipeline(cfg, verbose=True)
        pipeline.build()
        outcome = evaluate(pipeline, questions, k_values=k_values)
        results.append({"name": cfg["index_name"], "config": str(path),
                        "aggregate": outcome["aggregate"], "rows": outcome["rows"],
                        "index": pipeline.stats()})
    return {"table": format_table(results), "results": results}
