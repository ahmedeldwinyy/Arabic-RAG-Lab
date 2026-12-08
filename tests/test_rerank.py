from arabic_rag.lexical import BM25, tokenize_for_lexical
from arabic_rag.rerank import Candidate, _phrase, rerank, rrf_fuse

TEXTS = {
    "c1": "إدارة الجودة الشاملة نظام إداري يركز على رضا العملاء والتحسين المستمر",
    "c2": "ضبط الجودة يقيس النتائج بعد الإنتاج ويصحح الانحرافات عن المواصفات",
    "c3": "دلتا النيل تقع في شمال مصر على ساحل البحر المتوسط",
}


def test_rrf_fuse_merges_ranked_lists():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a"]], [1.0, 1.0], 60)
    ids = [cid for cid, _ in fused]
    assert ids[0] in ("a", "b")
    assert set(ids) == {"a", "b", "c"}
    assert dict(fused)["c"] < dict(fused)["a"]


def test_phrase_feature_counts_consecutive_tokens():
    query = tokenize_for_lexical("إدارة الجودة")
    chunk = tokenize_for_lexical(TEXTS["c1"])
    assert _phrase(query, chunk) == 1.0
    assert _phrase(tokenize_for_lexical("نهر الأمازون"), chunk) == 0.0


def test_rerank_prefers_the_on_topic_chunk():
    bm25 = BM25([tokenize_for_lexical(t) for t in TEXTS.values()])
    candidates = [Candidate(chunk_id=cid, dense=0.5, lexical=0.0) for cid in TEXTS]
    ranked = rerank("ما هي إدارة الجودة الشاملة؟", candidates, TEXTS, bm25.idf)
    assert ranked[0].chunk_id == "c1"
    assert ranked[0].features["coverage"] > 0


def test_rerank_handles_empty_candidates():
    assert rerank("سؤال", [], {}, {}) == []
