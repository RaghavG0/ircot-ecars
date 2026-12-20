from __future__ import annotations

import numpy as np
import pytest

from ircot_ecars.datasets.preprocessing import chunk_paragraphs, chunk_words
from ircot_ecars.retrieval.base import RetrievalError, RetrievedDoc, tokenize
from ircot_ecars.retrieval.bm25 import BM25Retriever
from ircot_ecars.retrieval.dense import DenseRetriever, HashingEncoder
from ircot_ecars.retrieval.factory import build_retriever
from ircot_ecars.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion, weighted_fusion
from ircot_ecars.retrieval.reranker import RerankingRetriever, rerank
from ircot_ecars.utils.config import RetrievalConfig

from .conftest import make_para


# ----------------------------------------------------------------- chunking
def test_chunk_words_windows_and_overlap():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_words(text, chunk_size=4, overlap=1)
    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_chunk_words_short_text_and_empty():
    assert chunk_words("a b c", 10, 2) == ["a b c"]
    assert chunk_words("   ", 10, 2) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, -1)])
def test_chunk_words_rejects_bad_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b c", size, overlap)


def test_chunk_paragraphs_keeps_title_and_source():
    para = make_para("T", " ".join(str(i) for i in range(12)))
    chunks = chunk_paragraphs([para], chunk_size=5, overlap=0)
    assert len(chunks) == 3
    assert all(c.title == "T" and c.source_pid == para.pid for c in chunks)
    assert len({c.pid for c in chunks}) == 3


# ----------------------------------------------------------------- BM25
def test_tokenize_lowercases_and_splits():
    assert tokenize("The Eiffel-Tower, in PARIS!") == ["the", "eiffel", "tower", "in", "paris"]
    assert "the" not in tokenize("The tower", remove_stopwords=True)


def test_bm25_ranks_relevant_paragraph_first(toy_corpus):
    bm25 = BM25Retriever.build(toy_corpus)
    hits = bm25.retrieve("capital of Germany", 3)
    assert hits[0].title == "Berlin"
    assert [h.rank for h in hits] == list(range(len(hits)))
    assert all(isinstance(h, RetrievedDoc) for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_bm25_title_field_contributes(toy_corpus):
    bm25 = BM25Retriever.build(toy_corpus)
    assert bm25.retrieve("Rhine", 1)[0].title == "Rhine"
    no_title = BM25Retriever.build(toy_corpus, title_weight=0.0)
    assert no_title.scores("Rhine").max() <= bm25.scores("Rhine").max()


def test_bm25_empty_and_unknown_queries(toy_corpus):
    bm25 = BM25Retriever.build(toy_corpus)
    assert bm25.retrieve("", 5) == []
    assert bm25.retrieve("zzzz qqqq", 5) == []
    assert bm25.retrieve("Paris", 0) == []


def test_bm25_k_larger_than_matches(toy_corpus):
    hits = BM25Retriever.build(toy_corpus).retrieve("Paris", 100)
    assert 0 < len(hits) <= len(toy_corpus)
    assert len({h.pid for h in hits}) == len(hits)


def test_bm25_idf_downweights_common_terms(toy_corpus):
    bm25 = BM25Retriever.build(toy_corpus)
    # "capital" occurs in 3 docs, "Rossum" in 1: the rare term should score higher on its doc.
    assert bm25.scores("Rossum").max() > bm25.scores("capital").max()


def test_bm25_save_load_roundtrip(tmp_path, toy_corpus):
    bm25 = BM25Retriever.build(toy_corpus)
    bm25.save(tmp_path)
    loaded = BM25Retriever.load(tmp_path, toy_corpus)
    np.testing.assert_allclose(loaded.scores("capital city"), bm25.scores("capital city"), rtol=1e-6)


def test_bm25_load_rejects_different_corpus(tmp_path, toy_corpus):
    BM25Retriever.build(toy_corpus).save(tmp_path)
    with pytest.raises(RetrievalError):
        BM25Retriever.load(tmp_path, toy_corpus[:-1])
    with pytest.raises(RetrievalError):
        BM25Retriever.load(tmp_path / "missing", toy_corpus)


# ----------------------------------------------------------------- dense
def test_hashing_encoder_is_normalised_and_deterministic():
    enc = HashingEncoder(64)
    a = enc.encode(["capital of France", "capital of France", ""])
    np.testing.assert_allclose(np.linalg.norm(a[:2], axis=1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(a[0], a[1])
    assert not a[2].any()


def test_dense_retrieval_with_faiss(toy_corpus):
    pytest.importorskip("faiss")
    dense = DenseRetriever.build(toy_corpus, HashingEncoder(512))
    assert dense.index is not None and dense.index.uses_faiss
    hits = dense.retrieve("Guido van Rossum programming language", 2)
    assert hits[0].title == "Python (language)"
    assert dense.retrieve("   ", 3) == []


def test_dense_retrieval_numpy_fallback(toy_corpus, monkeypatch):
    """Without FAISS the flat index falls back to numpy and ranks the same way."""
    import sys

    with_default = DenseRetriever.build(toy_corpus, HashingEncoder(512))
    monkeypatch.setitem(sys.modules, "faiss", None)  # makes `import faiss` raise ImportError
    fallback = DenseRetriever.build(toy_corpus, HashingEncoder(512))
    assert fallback.index is not None and not fallback.index.uses_faiss
    query = "Guido van Rossum programming language"
    a, b = fallback.retrieve(query, 3), with_default.retrieve(query, 3)
    assert a[0].title == b[0].title == "Python (language)"
    # Same scores; the order of exactly tied documents may differ between FAISS and numpy.
    assert [round(h.score, 5) for h in a] == [round(h.score, 5) for h in b]


def test_dense_save_load_and_encoder_mismatch(tmp_path, toy_corpus):
    dense = DenseRetriever.build(toy_corpus, HashingEncoder(128))
    dense.save(tmp_path)
    loaded = DenseRetriever.load(tmp_path, toy_corpus, HashingEncoder(128))
    assert [h.pid for h in loaded.retrieve("river", 3)] == [h.pid for h in dense.retrieve("river", 3)]
    with pytest.raises(RetrievalError):
        DenseRetriever.load(tmp_path, toy_corpus, HashingEncoder(64))


# ----------------------------------------------------------------- hybrid / rerank
def _doc(p, score, rank, name="x"):
    return RetrievedDoc(p, score, rank, name)


def test_rrf_rewards_agreement(toy_corpus):
    a, b, c = toy_corpus[:3]
    fused = reciprocal_rank_fusion([[_doc(a, 9, 0), _doc(b, 5, 1)], [_doc(b, 0.9, 0), _doc(c, 0.5, 1)]], rrf_k=60)
    assert fused[0][0].pid == b.pid  # in both lists
    assert pytest.approx(fused[0][1]) == 1 / 62 + 1 / 61


def test_weighted_fusion_min_max(toy_corpus):
    a, b = toy_corpus[:2]
    fused = weighted_fusion([_doc(a, 10, 0), _doc(b, 0, 1)], [_doc(b, 1.0, 0), _doc(a, 0.0, 1)], bm25_weight=0.8)
    assert fused[0][0].pid == a.pid


def test_hybrid_retriever_returns_k_unique(toy_corpus):
    hybrid = HybridRetriever(BM25Retriever.build(toy_corpus), DenseRetriever.build(toy_corpus, HashingEncoder(256)))
    hits = hybrid.retrieve("capital city of France", 3)
    assert len(hits) == 3 and len({h.pid for h in hits}) == 3
    assert hits[0].retriever == "hybrid"


class _LengthScorer:
    name = "length"

    def score(self, query, passages):
        return [float(len(p)) for p in passages]


def test_rerank_orders_by_scorer(toy_corpus):
    docs = [_doc(p, 0.0, i) for i, p in enumerate(toy_corpus)]
    reranked = rerank("q", docs, _LengthScorer(), top_k=2)
    lengths = [len(f"{d.title}. {d.text}") for d in reranked]
    assert lengths == sorted(lengths, reverse=True) and len(reranked) == 2
    assert rerank("q", [], _LengthScorer(), 3) == []


def test_reranking_retriever_wraps_base(toy_corpus):
    retriever = RerankingRetriever(BM25Retriever.build(toy_corpus), _LengthScorer(), candidates=5)
    assert retriever.name == "bm25+rerank"
    assert len(retriever.retrieve("capital", 2)) == 2


def test_factory_builds_and_caches_index(tmp_path, toy_corpus):
    cfg = RetrievalConfig(method="hybrid", dense={"model_name": "hashing-128"})
    retriever = build_retriever(cfg, toy_corpus, tmp_path)
    assert retriever.name == "hybrid"
    assert (tmp_path / "bm25_meta.json").is_file() and (tmp_path / "dense_meta.json").is_file()
    with pytest.raises(RetrievalError):
        build_retriever(cfg, [], tmp_path)
