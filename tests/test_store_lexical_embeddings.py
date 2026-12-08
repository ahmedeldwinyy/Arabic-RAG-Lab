import numpy as np
import pytest

from arabic_rag.embeddings import HashingEmbedder, build_embedder
from arabic_rag.lexical import BM25, tokenize_for_lexical
from arabic_rag.store import VectorStore


def test_vector_store_exact_search_matches_brute_force():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(20, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    store = VectorStore(dim=8)
    store.add([f"c{i}" for i in range(20)], vectors)
    query = vectors[7]
    hits = store.search(query, k=3)
    brute = np.argsort(-(vectors @ query))[:3]
    assert [h[0] for h in hits] == [f"c{i}" for i in brute]
    assert hits[0][0] == "c7"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_vector_store_roundtrip(tmp_path):
    store = VectorStore(dim=4)
    store.add(["a", "b"], np.eye(4, dtype=np.float32)[:2])
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.ids == ["a", "b"]
    assert loaded.search(np.eye(4, dtype=np.float32)[1], k=1)[0][0] == "b"


def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder(dim=128)
    first = embedder.embed_documents(["إدارة الجودة", "ضبط الجودة"])
    second = HashingEmbedder(dim=128).embed_documents(["إدارة الجودة", "ضبط الجودة"])
    assert np.allclose(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)


def test_hashing_embedder_prefers_related_text():
    embedder = HashingEmbedder(dim=512)
    vectors = embedder.embed_documents([
        "إدارة الجودة الشاملة في المؤسسات",
        "دلتا النيل في شمال مصر",
        "إدارة الجودة في الجامعات",
    ])
    query = embedder.embed_query("الجودة في الجامعات")
    assert float(query @ vectors[2]) > float(query @ vectors[1])


def test_build_embedder_falls_back_to_hashing():
    embedder = build_embedder({"backend": "hashing", "dim": 64}, verbose=False)
    assert embedder.name == "hashing"
    assert embedder.dim == 64


def test_bm25_ranks_the_matching_document_first():
    docs = [
        tokenize_for_lexical("إدارة الجودة الشاملة نظام إداري"),
        tokenize_for_lexical("نهر النيل أطول أنهار العالم"),
        tokenize_for_lexical("كرة القدم رياضة شعبية"),
    ]
    bm25 = BM25(docs)
    hits = bm25.top_k(tokenize_for_lexical("نهر النيل"), k=3)
    assert hits[0][0] == 1


def test_bm25_ignores_unknown_terms():
    bm25 = BM25([tokenize_for_lexical("إدارة الجودة")])
    assert bm25.top_k(["مصطلحغيرموجود"], k=1) == []
