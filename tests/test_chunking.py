import pytest

from arabic_rag.chunking import (FixedWindowChunker, StructureAwareChunker,
                                 build_chunker, chunk_corpus, chunk_stats)
from arabic_rag.loaders import Document

DOC = Document(doc_id="doc1", title="عنوان", path="doc1.txt", text=(
    "إدارة الجودة هي الطريقة التي تضمن أن جميع الأنشطة الضرورية لتصميم وتطوير المنتج "
    "تعمل كما هو مخطط لها. وتشمل ضبط الجودة وضمان الجودة وتحسين الأداء باستمرار. "
    "أما ضمان الجودة فيركز على منع الأخطاء قبل وقوعها من خلال إجراءات موثقة. "
    "ويقيس ضبط الجودة النتائج بعد الإنتاج ويصحح الانحرافات عن المواصفات المطلوبة. "
    "وتستخدم المؤسسات مؤشرات أداء لقياس التحسن في العمليات والخدمات سنويا. "
) * 2)


def test_fixed_window_respects_budget():
    chunks = FixedWindowChunker(max_chars=120, overlap=0).split("doc1", "عنوان", DOC.text)
    assert len(chunks) > 1
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.strategy == "fixed" for c in chunks)


def test_fixed_window_overlap_repeats_text():
    plain = FixedWindowChunker(max_chars=120, overlap=0).split("doc1", "عنوان", DOC.text)
    overlapped = FixedWindowChunker(max_chars=120, overlap=30).split("doc1", "عنوان", DOC.text)
    assert len(overlapped) >= len(plain)
    assert sum(len(c.text) for c in overlapped) > sum(len(c.text) for c in plain)


def test_structure_chunker_respects_budget_and_keeps_sentences():
    chunks = StructureAwareChunker(max_chars=200, min_chars=80, overlap_sentences=1).split(
        "doc1", "عنوان", DOC.text)
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.text.strip().endswith(("।", ".")) or len(c.text) < 200 for c in chunks)


def test_structure_chunker_prepends_title_only_for_embedding():
    chunks = StructureAwareChunker(max_chars=200, min_chars=80, prepend_title=True).split(
        "doc1", "عنوان", DOC.text)
    assert chunks[0].embed_text.startswith("عنوان")
    assert not chunks[0].text.startswith("عنوان")


def test_chunk_ids_are_unique_and_deterministic():
    first = chunk_corpus([DOC], {"strategy": "structure", "max_chars": 200})
    second = chunk_corpus([DOC], {"strategy": "structure", "max_chars": 200})
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)


def test_chunk_offsets_point_back_into_the_document():
    chunks = chunk_corpus([DOC], {"strategy": "structure", "max_chars": 200})
    for chunk in chunks:
        assert DOC.text[chunk.start:chunk.end].strip() == chunk.text.strip()


def test_build_chunker_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        build_chunker({"strategy": "magic"})


def test_chunk_stats():
    chunks = chunk_corpus([DOC], {"strategy": "fixed", "max_chars": 150})
    stats = chunk_stats(chunks)
    assert stats["chunks"] == len(chunks)
    assert stats["max_chars"] <= 150
