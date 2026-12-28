"""Lean hybrid retrieval (BM25 + dense vector + RRF) with optional reranking.

Designed to stay zero-PyTorch by default for Streamlit Cloud and slim Docker images:
- Pure-Python Okapi BM25 index (no extra dependencies, preserves technical IDs/acronyms)
- Weighted Reciprocal Rank Fusion (RRF) combining dense vector and BM25 rankings
- Optional pluggable cross-encoder reranking via `flashrank` (ONNX) or
  `sentence-transformers` (`CrossEncoder`) when installed and enabled.
"""
import hashlib
import logging
import math
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.config import (
    HYBRID_BM25_WEIGHT,
    HYBRID_CANDIDATE_K,
    HYBRID_VECTOR_WEIGHT,
    RERANKER_MODEL,
    RERANKER_PROVIDER,
    RETRIEVAL_TOP_K,
    RRF_K,
)

logger = logging.getLogger(__name__)

# Matches technical tokens such as "sha-256", "gpt-4o-mini", "python:3.12-slim",
# "rag-chroma", and plain alphanumeric words/numbers.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*")


def tokenize_text(text: str) -> List[str]:
    """Lowercase tokenizer preserving technical identifiers and adding sub-tokens."""
    lowered = (text or "").lower()
    tokens: List[str] = []
    for match in _TOKEN_RE.findall(lowered):
        tokens.append(match)
        # Also index sub-parts of hyphen/dot/slash/colon compounds so both exact
        # identifier queries ("sha-256") and component queries ("256", "3.12") match.
        if any(sep in match for sep in ("-", "_", "/", ":", ".")):
            for part in re.split(r"[-_/:.]+", match):
                if part and part != match:
                    tokens.append(part)
    return tokens


def _doc_dedup_key(doc: Any) -> str:
    """Stable deduplication key for LangChain Documents or duck-typed fakes."""
    metadata = getattr(doc, "metadata", {}) or {}
    content = getattr(doc, "page_content", str(doc))
    content_hash = metadata.get("content_hash")
    chunk_id = metadata.get("chunk_id")
    source = metadata.get("original_filename") or metadata.get("source") or ""
    if content_hash is not None and chunk_id is not None:
        return f"hash:{content_hash}:chunk:{chunk_id}"
    digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"src:{source}:chunk:{chunk_id}:digest:{digest}"


class BM25Index:
    """Lightweight Okapi BM25 index (k1=1.5, b=0.75) with zero external deps."""

    def __init__(
        self,
        documents: Sequence[Any],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], List[str]] = tokenize_text,
    ):
        self.documents: List[Any] = list(documents or [])
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer

        self._doc_term_freqs: List[Counter] = []
        self._doc_lengths: List[int] = []
        doc_freq: Counter = Counter()

        for doc in self.documents:
            content = getattr(doc, "page_content", str(doc))
            tokens = self.tokenizer(content)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                doc_freq[term] += 1

        self._n_docs = len(self.documents)
        self._avgdl = (sum(self._doc_lengths) / self._n_docs) if self._n_docs else 0.0
        # Standard Lucene/BM25+ non-negative IDF variant prevents zero/negative weights on tiny corpora.
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def search_with_scores(self, query: str, k: int = RETRIEVAL_TOP_K) -> List[Tuple[Any, float]]:
        """Return up to k documents with positive BM25 scores, sorted descending."""
        if not self.documents or k <= 0:
            return []
        query_tokens = self.tokenizer(query)
        if not query_tokens:
            return []

        unique_terms = list(dict.fromkeys(query_tokens))
        scored: List[Tuple[int, float]] = []

        for idx, tf in enumerate(self._doc_term_freqs):
            dl = self._doc_lengths[idx]
            if dl == 0:
                continue
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl)) if self._avgdl > 0 else self.k1
            score = 0.0
            for term in unique_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [(self.documents[idx], round(score, 6)) for idx, score in scored[:k]]

    def search(self, query: str, k: int = RETRIEVAL_TOP_K) -> List[Any]:
        return [doc for doc, _ in self.search_with_scores(query, k=k)]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Tuple[Sequence[Any], float]],
    rrf_k: int = RRF_K,
    top_k: Optional[int] = None,
) -> List[Tuple[Any, float]]:
    """Fuse multiple ranked document lists via weighted Reciprocal Rank Fusion.

    Each entry in `ranked_lists` is `(documents, weight)`.
    Score formula: sum(weight / (rrf_k + rank)) with 1-based rank.
    """
    scores: Dict[str, float] = {}
    docs_by_key: Dict[str, Any] = {}
    first_seen: Dict[str, int] = {}
    counter = 0

    for docs, weight in ranked_lists:
        if weight <= 0:
            continue
        seen_in_list = set()
        for rank, doc in enumerate(docs or [], start=1):
            key = _doc_dedup_key(doc)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            if key not in docs_by_key:
                docs_by_key[key] = doc
                first_seen[key] = counter
                counter += 1
            scores[key] = scores.get(key, 0.0) + (weight / (rrf_k + rank))

    ordered_keys = sorted(scores.keys(), key=lambda k: (-scores[k], first_seen[k]))
    if top_k is not None and top_k >= 0:
        ordered_keys = ordered_keys[:top_k]
    return [(docs_by_key[k], round(scores[k], 6)) for k in ordered_keys]


def _resolve_optional_reranker(provider: str = RERANKER_PROVIDER, model: str = RERANKER_MODEL):
    """Resolve an optional lightweight reranker without requiring heavy dependencies.

    Returns `(name, callable_or_none)` where callable maps `(query, docs, top_k) -> [(doc, score), ...]`.
    """
    choice = (provider or "auto").strip().lower()
    if choice in {"none", "off", "rrf", "disabled"}:
        return "rrf", None

    if choice in {"auto", "flashrank"}:
        try:
            from flashrank import Ranker, RerankRequest

            ranker_kwargs = {"model_name": model} if model else {}
            ranker = Ranker(**ranker_kwargs)

            def _flashrank_rerank(query: str, docs: Sequence[Any], top_k: int) -> List[Tuple[Any, float]]:
                passages = [
                    {"id": idx, "text": getattr(doc, "page_content", str(doc))}
                    for idx, doc in enumerate(docs)
                ]
                results = ranker.rerank(RerankRequest(query=query, passages=passages))
                ranked = sorted(results, key=lambda item: float(item.get("score", 0.0)), reverse=True)
                return [(docs[int(item["id"])], float(item.get("score", 0.0))) for item in ranked[:top_k]]

            return "flashrank", _flashrank_rerank
        except Exception as exc:
            if choice == "flashrank":
                logger.warning("Requested flashrank reranker unavailable (%s); falling back to RRF.", exc)

    if choice in {"auto", "cross_encoder", "cross-encoder"}:
        try:
            from sentence_transformers import CrossEncoder

            model_name = model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
            encoder = CrossEncoder(model_name)

            def _ce_rerank(query: str, docs: Sequence[Any], top_k: int) -> List[Tuple[Any, float]]:
                pairs = [(query, getattr(doc, "page_content", str(doc))) for doc in docs]
                raw_scores = encoder.predict(pairs)
                ranked = sorted(
                    zip(docs, [float(s) for s in raw_scores]),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
                return ranked[:top_k]

            return "cross_encoder", _ce_rerank
        except Exception as exc:
            if choice in {"cross_encoder", "cross-encoder"}:
                logger.warning("Requested cross_encoder reranker unavailable (%s); falling back to RRF.", exc)

    return "rrf", None


class HybridRetriever:
    """Combines dense vector search with pure-Python BM25 via RRF and optional reranking.

    Compatible with LangChain's `.invoke(query)` retriever interface and supports
    optional dependency injection for unit tests.
    """

    def __init__(
        self,
        dense_retriever: Any,
        documents_provider: Optional[Callable[[], Sequence[Any]]] = None,
        top_k: int = RETRIEVAL_TOP_K,
        candidate_k: int = HYBRID_CANDIDATE_K,
        vector_weight: float = HYBRID_VECTOR_WEIGHT,
        bm25_weight: float = HYBRID_BM25_WEIGHT,
        rrf_k: int = RRF_K,
        reranker_provider: str = RERANKER_PROVIDER,
        reranker_model: str = RERANKER_MODEL,
        reranker_fn: Optional[Callable[[str, Sequence[Any], int], List[Tuple[Any, float]]]] = None,
        reranker_name: Optional[str] = None,
    ):
        self.dense_retriever = dense_retriever
        self.documents_provider = documents_provider
        self.top_k = max(1, int(top_k))
        self.candidate_k = max(self.top_k, int(candidate_k))
        self.vector_weight = float(vector_weight)
        self.bm25_weight = float(bm25_weight)
        self.rrf_k = max(1, int(rrf_k))
        self._reranker_provider = reranker_provider
        self._reranker_model = reranker_model
        self._reranker_fn = reranker_fn
        self._reranker_name = reranker_name
        self._reranker_initialized = reranker_fn is not None

        self._bm25_index: Optional[BM25Index] = None
        self._bm25_doc_signature: Optional[Tuple[int, str]] = None

    def _get_reranker(self) -> Tuple[str, Optional[Callable[[str, Sequence[Any], int], List[Tuple[Any, float]]]]]:
        if not self._reranker_initialized:
            self._reranker_name, self._reranker_fn = _resolve_optional_reranker(
                self._reranker_provider,
                self._reranker_model,
            )
            self._reranker_initialized = True
        return self._reranker_name or "rrf", self._reranker_fn

    def _get_bm25_index(self) -> Optional[BM25Index]:
        if self.documents_provider is None or self.bm25_weight <= 0:
            return None
        try:
            docs = list(self.documents_provider() or [])
        except Exception as exc:
            logger.warning("Unable to load documents for BM25 index (%s); using dense retrieval only.", exc)
            return None

        if not docs:
            return None

        # Full-key signature check so BM25 refreshes whenever any chunk is added, removed, or changed.
        key_blob = "|".join(_doc_dedup_key(doc) for doc in docs)
        signature = (len(docs), hashlib.sha256(key_blob.encode("utf-8", errors="replace")).hexdigest()[:16])
        if self._bm25_index is None or self._bm25_doc_signature != signature:
            self._bm25_index = BM25Index(docs)
            self._bm25_doc_signature = signature
        return self._bm25_index

    @property
    def retrieval_mode(self) -> str:
        """Describe the active retrieval/reranking strategy honestly."""
        has_bm25 = self.documents_provider is not None and self.bm25_weight > 0
        base = "hybrid_rrf" if has_bm25 else "dense"
        reranker_name, reranker_fn = self._get_reranker()
        if reranker_fn is not None and reranker_name not in {"rrf", "none"}:
            return f"{base}+{reranker_name}"
        return base

    def retrieve_with_scores(self, query: str) -> List[Tuple[Any, float]]:
        dense_docs: List[Any] = []
        if self.dense_retriever is not None and self.vector_weight > 0:
            try:
                dense_docs = list(self.dense_retriever.invoke(query) or [])
            except Exception as exc:
                logger.warning("Dense retrieval failed (%s); falling back to BM25 if available.", exc)

        bm25_index = self._get_bm25_index()
        bm25_docs: List[Any] = []
        if bm25_index is not None:
            bm25_docs = bm25_index.search(query, k=self.candidate_k)

        if dense_docs and bm25_docs:
            fused = reciprocal_rank_fusion(
                [(dense_docs, self.vector_weight), (bm25_docs, self.bm25_weight)],
                rrf_k=self.rrf_k,
                top_k=self.candidate_k,
            )
        elif bm25_docs:
            fused = reciprocal_rank_fusion([(bm25_docs, 1.0)], rrf_k=self.rrf_k, top_k=self.candidate_k)
        elif dense_docs:
            fused = reciprocal_rank_fusion([(dense_docs, 1.0)], rrf_k=self.rrf_k, top_k=self.candidate_k)
        else:
            return []

        reranker_name, reranker_fn = self._get_reranker()
        if reranker_fn is not None and len(fused) > 1:
            try:
                candidates = [doc for doc, _ in fused]
                reranked = reranker_fn(query, candidates, self.top_k)
                if reranked:
                    return reranked
            except Exception as exc:
                logger.warning("Reranker '%s' failed (%s); falling back to RRF order.", reranker_name, exc)

        return fused[: self.top_k]

    def invoke(self, query: str) -> List[Any]:
        return [doc for doc, _ in self.retrieve_with_scores(query)]
