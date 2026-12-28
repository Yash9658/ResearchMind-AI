"""Unit tests for pure-Python BM25, RRF fusion, and HybridRetriever."""
from types import SimpleNamespace

import pytest

pytest.importorskip("dotenv")

from src.hybrid_retriever import (
    BM25Index,
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize_text,
)


def _doc(text, source="notes.md", chunk_id=0, content_hash="abc123"):
    return SimpleNamespace(
        page_content=text,
        metadata={"original_filename": source, "chunk_id": chunk_id, "content_hash": content_hash},
    )


class FakeDenseRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.calls = 0

    def invoke(self, query):
        self.calls += 1
        return list(self.docs)


def test_tokenize_text_preserves_technical_identifiers():
    tokens = tokenize_text("Uses SHA-256 hashing, gpt-4o-mini, and python:3.12-slim.")
    assert "sha-256" in tokens
    assert "sha" in tokens
    assert "256" in tokens
    assert "gpt-4o-mini" in tokens
    assert "python:3.12-slim" in tokens


def test_bm25_matches_exact_acronyms_and_identifiers():
    docs = [
        _doc("General overview of cloud deployments and containers.", chunk_id=0),
        _doc("The collection name is rag-chroma using SHA-256 deduplication.", chunk_id=1),
        _doc("Streamlit runs on port 8501 with Excel parsing via openpyxl.", chunk_id=2),
    ]
    index = BM25Index(docs)

    results = index.search_with_scores("SHA-256 rag-chroma", k=2)
    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == 1
    assert results[0][1] > 0

    assert index.search("nonexistentxyz", k=2) == []
    assert index.search("", k=2) == []


def test_bm25_handles_empty_corpus_and_empty_document():
    assert BM25Index([]).search("query", k=3) == []
    assert BM25Index([_doc("", chunk_id=0)]).search("query", k=3) == []


def test_reciprocal_rank_fusion_merges_and_deduplicates():
    d0 = _doc("shared top doc", chunk_id=0)
    d1 = _doc("dense only", chunk_id=1)
    d2 = _doc("bm25 only", chunk_id=2)

    fused = reciprocal_rank_fusion([([d0, d1], 0.7), ([d2, d0], 0.3)], rrf_k=60, top_k=3)
    keys = [doc.metadata["chunk_id"] for doc, _ in fused]
    assert keys[0] == 0  # Appears in both lists -> highest combined RRF score
    assert set(keys) == {0, 1, 2}


def test_hybrid_retriever_combines_dense_and_bm25_and_refreshes_cache():
    d0 = _doc("Semantic doc about document ingestion pipelines.", chunk_id=0)
    d1 = _doc("Exact config note: MAX_UPLOAD_MB defaults to 15 MB.", chunk_id=1)
    d2 = _doc("Docker compose mounts /app/.chroma volume.", chunk_id=2)
    corpus = [d0, d1]

    hybrid = HybridRetriever(
        dense_retriever=FakeDenseRetriever([d0]),
        documents_provider=lambda: corpus,
        top_k=2,
        candidate_k=4,
        vector_weight=0.7,
        bm25_weight=0.3,
        reranker_provider="none",
    )
    assert hybrid.retrieval_mode == "hybrid_rrf"

    first = hybrid.invoke("MAX_UPLOAD_MB")
    assert [d.metadata["chunk_id"] for d in first] == [0, 1]

    # Mutate corpus in place -> BM25 signature invalidates and picks up d2.
    corpus.append(d2)
    second = hybrid.invoke("/app/.chroma")
    assert any(d.metadata["chunk_id"] == 2 for d in second)


def test_hybrid_retriever_supports_custom_reranker_and_fallback():
    d0 = _doc("Doc A", chunk_id=0)
    d1 = _doc("Doc B", chunk_id=1)

    def reverse_reranker(query, docs, top_k):
        return [(d, 1.0 - idx * 0.1) for idx, d in enumerate(reversed(docs))][:top_k]

    hybrid = HybridRetriever(
        dense_retriever=FakeDenseRetriever([d0, d1]),
        documents_provider=lambda: [d0, d1],
        top_k=2,
        reranker_fn=reverse_reranker,
        reranker_name="custom_ce",
    )
    assert hybrid.retrieval_mode == "hybrid_rrf+custom_ce"
    results = hybrid.invoke("Doc")
    assert [d.metadata["chunk_id"] for d in results] == [1, 0]

    def failing_reranker(query, docs, top_k):
        raise RuntimeError("model load failed")

    fallback = HybridRetriever(
        dense_retriever=FakeDenseRetriever([d0, d1]),
        documents_provider=lambda: [d0, d1],
        top_k=2,
        reranker_fn=failing_reranker,
        reranker_name="broken_ce",
    )
    assert [d.metadata["chunk_id"] for d in fallback.invoke("Doc")] == [0, 1]


def test_hybrid_retriever_falls_back_to_bm25_when_dense_fails():
    class BrokenDense:
        def invoke(self, query):
            raise RuntimeError("chroma offline")

    d0 = _doc("FastAPI exposes /query/stream SSE endpoint.", chunk_id=0)
    hybrid = HybridRetriever(
        dense_retriever=BrokenDense(),
        documents_provider=lambda: [d0],
        top_k=2,
        reranker_provider="none",
    )
    results = hybrid.invoke("SSE /query/stream")
    assert len(results) == 1
    assert results[0].metadata["chunk_id"] == 0
