import json
from pathlib import Path

import pytest

from arabic_rag.config import load_config
from arabic_rag.evaluate import (answer_grounding, citation_rate, evaluate,
                                 validate_questions)
from arabic_rag.pipeline import RagPipeline

CORPUS = {
    "quality": "إدارة الجودة الشاملة نظام إداري يركز على رضا العملاء والتحسين المستمر في كل العمليات. "
               "وتشمل ضبط الجودة وضمان الجودة وقياس الأداء سنويا في المؤسسات التعليمية والصناعية.",
    "nile": "نهر النيل يبلغ طوله حوالي 6650 كم ويغطي حوضه إحدى عشرة دولة في شرق أفريقيا. "
            "وتعتمد مصر على النيل في حوالي 97 بالمئة من مياه الري والشرب.",
}


@pytest.fixture()
def pipeline(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in CORPUS.items():
        (corpus / f"{name}.txt").write_text(text * 3, encoding="utf-8")
    cfg = load_config(None, {
        "corpus_dir": str(corpus),
        "artifacts_dir": str(tmp_path / "artifacts"),
        "index_name": "test",
        "embedding.backend": "hashing",
        "generation.backend": "extractive",
        "chunking.max_chars": 200,
        "chunking.min_chars": 80,
        "eval.questions": str(tmp_path / "questions.jsonl"),
    })
    return RagPipeline(cfg, verbose=False)


def test_pipeline_builds_and_retrieves(pipeline):
    meta = pipeline.build()
    assert meta["documents"] == 2
    assert meta["chunks"] >= 2
    hits = pipeline.search("كم يبلغ طول نهر النيل؟", k=3)
    assert hits
    assert hits[0].chunk.doc_id == "nile"


def test_pipeline_answers_with_citations(pipeline):
    pipeline.build()
    answer = pipeline.ask("كم يبلغ طول نهر النيل؟", k=3)
    assert answer.mode == "extractive"
    assert "6650" in answer.text
    assert answer.citations
    assert answer.contexts


def test_pipeline_reuses_index_and_detects_config_change(pipeline, tmp_path):
    pipeline.build()
    second = RagPipeline(pipeline.cfg, verbose=False)
    assert second.build()["chunks"] == pipeline.stats()["chunks"]
    pipeline.cfg["chunking"]["max_chars"] = 300  # type: ignore[index]
    changed = RagPipeline(pipeline.cfg, verbose=False)
    assert changed.fingerprint != pipeline.fingerprint


def test_document_texts_rebuilds_full_documents(pipeline):
    pipeline.build()
    texts = pipeline.document_texts()
    assert set(texts) == set(CORPUS)
    assert "97" in texts["nile"]


def test_validate_questions_flags_missing_docs_and_answers(pipeline):
    pipeline.build()
    questions = [
        {"qid": "a", "question": "؟", "gold_doc": "nile", "gold_answer": "6650"},
        {"qid": "b", "question": "؟", "gold_doc": "missing", "gold_answer": "x"},
        {"qid": "c", "question": "؟", "gold_doc": "nile", "gold_answer": "نص غير موجود"},
    ]
    problems = validate_questions(questions, list(CORPUS), pipeline.document_texts())
    assert len(problems) == 2
    assert any("missing" in p for p in problems)
    assert any("verbatim" in p for p in problems)


def test_answer_grounding_and_citation_rate():
    answer = "نهر النيل طوله 6650 كم [1]. وتعتمد مصر عليه في الري [1]."
    assert answer_grounding(answer, [CORPUS["nile"]]) > 0.6
    assert answer_grounding("كلام لا علاقة له بالسياق [1]", [CORPUS["nile"]]) < 0.5
    assert citation_rate(answer) == 1.0
    assert citation_rate("جملة بدون مرجع.") == 0.0


def test_evaluate_reports_expected_metrics(pipeline):
    pipeline.build()
    questions = [
        {"qid": "q1", "question": "كم يبلغ طول نهر النيل؟", "gold_doc": "nile", "gold_answer": "6650"},
        {"qid": "q2", "question": "ما هي إدارة الجودة الشاملة؟", "gold_doc": "quality",
         "gold_answer": "نظام إداري"},
    ]
    outcome = evaluate(pipeline, questions, k_values=(1, 3))
    aggregate = outcome["aggregate"]
    assert aggregate["questions"] == 2
    assert aggregate["hit@1"] == 1.0
    assert aggregate["answer_acc"] >= 0.5
    assert len(outcome["rows"]) == 2
    assert outcome["rows"][0]["mode"] == "extractive"


def test_committed_question_set_is_valid():
    root = Path(__file__).resolve().parents[1]
    questions = [json.loads(line) for line in
                 (root / "data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(questions) >= 40
    corpus_ids = {p.stem for p in (root / "data/corpus").glob("*.txt")}
    assert {q["gold_doc"] for q in questions} <= corpus_ids
    assert len({q["qid"] for q in questions}) == len(questions)
