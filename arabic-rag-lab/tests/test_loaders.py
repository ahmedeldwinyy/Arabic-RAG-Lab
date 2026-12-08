from pathlib import Path

import pytest

from arabic_rag.loaders import (load_corpus, load_document, read_pdf,
                                repair_arabic_pdf_text)

ROOT = Path(__file__).resolve().parents[1]


def test_load_txt_document(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("إدارة الجودة\nهي الطريقة التي تضمن أن جميع الأنشطة تعمل كما هو مخطط لها.", encoding="utf-8")
    doc = load_document(path)
    assert doc.doc_id == "doc"
    assert doc.title == "إدارة الجودة"
    assert "الجودة" in doc.text


def test_load_corpus_sorted_and_non_empty(tmp_path):
    (tmp_path / "b.txt").write_text("نص عربي طويل بما يكفي للتحقق من التحميل " * 5, encoding="utf-8")
    (tmp_path / "a.txt").write_text("نص آخر عربي طويل بما يكفي للتحقق من التحميل " * 5, encoding="utf-8")
    docs = load_corpus(tmp_path)
    assert [d.doc_id for d in docs] == ["a", "b"]


def test_load_corpus_rejects_empty_documents(tmp_path):
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError):
        load_corpus(tmp_path)


def test_load_corpus_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "nope")


def test_repair_leaves_logical_text_alone():
    logical = "إدارة الجودة هي الطريقة التي تضمن أن جميع الأنشطة الضرورية تعمل كما هو مخطط لها"
    assert repair_arabic_pdf_text(logical) == logical


def test_repair_restores_mirrored_line():
    logical = "إدارة الجودة هي الطريقة التي تضمن أن جميع الأنشطة الضرورية تعمل كما هو مخطط لها"
    mirrored = logical[::-1]
    repaired = repair_arabic_pdf_text(mirrored)
    assert repaired == logical


def test_repair_maps_presentation_forms():
    shaped = "ﺇﺩﺍﺭﺓ ﺍﻟﺠﻮﺩﺓ ﻫﻲ ﺍﻟﻄﺮﻳﻘﺔ ﺍﻟﺘﻲ ﺗﻀﻤﻦ ﺃﻥ ﺟﻤﻴﻊ ﺍﻷﻧﺸﻄﺔ"
    repaired = repair_arabic_pdf_text(shaped)
    assert "ا" in repaired and "ﺇ" not in repaired


@pytest.mark.skipif(not (ROOT / "data/pdf_samples/kaizen-sample.pdf").exists(),
                    reason="sample PDF not generated (run scripts/make_pdf_samples.py)")
def test_read_pdf_returns_arabic_text():
    text = read_pdf(ROOT / "data/pdf_samples/kaizen-sample.pdf")
    assert len(text) > 200
    assert any("\u0600" <= ch <= "\u06ff" for ch in text)
