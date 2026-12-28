"""Reproducible evaluation harness comparing vanilla RAG vs. agentic LangGraph RAG."""
import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ABSTENTION_PHRASES = (
    "could not find",
    "cannot find",
    "not mentioned",
    "no mention",
    "does not mention",
    "doesn't mention",
    "do not mention",
    "don't mention",
    "not specified",
    "not provided",
    "not included",
    "not referenced",
    "does not reference",
    "do not reference",
    "not covered",
    "not described",
    "does not contain",
    "doesn't contain",
    "no information",
    "no record of",
    "nothing in the",
    "cannot verify",
    "not supported by the",
    "insufficient",
    "not available in the",
    "don't have enough",
    "do not have enough",
    "not stated",
    "not documented",
)


class _StaticRetriever:
    """Thin retriever shim returning pre-fetched dense candidates to avoid duplicate embedding calls."""

    def __init__(self, docs: Sequence[Any]):
        self._docs = list(docs)

    def invoke(self, _query: str) -> List[Any]:
        return list(self._docs)


def collect_doc_paths(
    doc_path: Optional[str] = None,
    docs_dir: Optional[str] = None,
    allowed_extensions: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Resolve either a single document file or all supported non-hidden files in a directory."""
    if docs_dir:
        folder = Path(docs_dir)
        if not folder.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {folder}")
        ext_set = {ext.lower().lstrip(".") for ext in (allowed_extensions or [])}
        paths = []
        for entry in sorted(folder.iterdir()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if ext_set and entry.suffix.lower().lstrip(".") not in ext_set:
                continue
            paths.append(entry)
        if not paths:
            raise ValueError(f"No supported documents found in directory: {folder}")
        return paths

    if not doc_path:
        raise ValueError("Provide either --doc or --docs-dir.")
    target = Path(doc_path)
    if not target.is_file():
        raise FileNotFoundError(f"Document file not found: {target}")
    return [target]


def _doc_source_name(doc: Any) -> str:
    metadata = getattr(doc, "metadata", {}) or {}
    raw = metadata.get("original_filename") or metadata.get("source") or ""
    return os.path.basename(str(raw)) if raw else ""


def score_retrieval_item(
    docs: Sequence[Any],
    expected_sources: Sequence[str],
    expected_evidence: Sequence[str],
) -> Dict[str, Any]:
    """Compute Hit@K, MRR@K, source-doc recall, and exact evidence recall for top-K chunks."""
    exp_sources = [s.strip() for s in (expected_sources or []) if s and s.strip()]
    exp_sources_lower = {s.lower() for s in exp_sources}
    exp_evidence = [e.strip() for e in (expected_evidence or []) if e and e.strip()]
    exp_evidence_lower = [e.lower() for e in exp_evidence]

    retrieved_sources: List[str] = []
    combined_parts: List[str] = []
    first_relevant_rank: Optional[int] = None

    for rank, doc in enumerate(docs or [], start=1):
        src = _doc_source_name(doc)
        retrieved_sources.append(src)
        content_lower = (getattr(doc, "page_content", str(doc)) or "").lower()
        combined_parts.append(content_lower)

        if first_relevant_rank is None and (exp_sources_lower or exp_evidence_lower):
            src_ok = (not exp_sources_lower) or (src.lower() in exp_sources_lower)
            ev_ok = (not exp_evidence_lower) or any(ev in content_lower for ev in exp_evidence_lower)
            if src_ok and ev_ok:
                first_relevant_rank = rank

    retrieved_sources_lower = {s.lower() for s in retrieved_sources if s}
    if exp_sources_lower:
        source_hits = sum(1 for s in exp_sources_lower if s in retrieved_sources_lower)
        doc_recall = source_hits / len(exp_sources_lower)
    else:
        doc_recall = 1.0

    combined_text = "\n\n".join(combined_parts)
    if exp_evidence_lower:
        ev_hits = sum(1 for ev in exp_evidence_lower if ev in combined_text)
        evidence_recall = ev_hits / len(exp_evidence_lower)
    else:
        evidence_recall = 1.0

    if not exp_sources_lower and not exp_evidence_lower:
        hit_at_k = 1.0
        mrr = 1.0
    else:
        hit_at_k = 1.0 if first_relevant_rank is not None else 0.0
        mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0

    return {
        "retrieved_sources": retrieved_sources,
        "doc_recall_at_k": round(doc_recall, 4),
        "all_sources_hit": 1.0 if doc_recall == 1.0 else 0.0,
        "evidence_recall_at_k": round(evidence_recall, 4),
        "hit_at_k": round(hit_at_k, 4),
        "mrr": round(mrr, 4),
    }


def compute_retrieval_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate retrieval metrics across answerable questions (skips unanswerable traps)."""
    answerable = [r for r in records if not r.get("expect_abstention")]
    if not answerable:
        return {
            "total": 0,
            "hit_at_k": 0.0,
            "all_sources_hit": 0.0,
            "doc_recall_at_k": 0.0,
            "evidence_recall_at_k": 0.0,
            "mrr": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "by_category": {},
        }

    latencies = [float(r.get("latency_ms", 0.0)) for r in answerable]
    by_category: Dict[str, Dict[str, Any]] = {}
    for rec in answerable:
        cat = str(rec.get("category", "uncategorized"))
        by_category.setdefault(cat, {"records": []})["records"].append(rec)

    cat_summary: Dict[str, Dict[str, Any]] = {}
    for cat, bucket in sorted(by_category.items()):
        items = bucket["records"]
        n = len(items)
        cat_summary[cat] = {
            "total": n,
            "hit_at_k": round(sum(float(x["hit_at_k"]) for x in items) / n, 4),
            "all_sources_hit": round(sum(float(x["all_sources_hit"]) for x in items) / n, 4),
            "evidence_recall_at_k": round(sum(float(x["evidence_recall_at_k"]) for x in items) / n, 4),
            "mrr": round(sum(float(x["mrr"]) for x in items) / n, 4),
        }

    n = len(answerable)
    return {
        "total": n,
        "hit_at_k": round(sum(float(r["hit_at_k"]) for r in answerable) / n, 4),
        "all_sources_hit": round(sum(float(r["all_sources_hit"]) for r in answerable) / n, 4),
        "doc_recall_at_k": round(sum(float(r["doc_recall_at_k"]) for r in answerable) / n, 4),
        "evidence_recall_at_k": round(sum(float(r["evidence_recall_at_k"]) for r in answerable) / n, 4),
        "mrr": round(sum(float(r["mrr"]) for r in answerable) / n, 4),
        "p50_latency_ms": round(percentile(latencies, 50), 2),
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "by_category": cat_summary,
    }


def format_retrieval_markdown_table(
    dense: Dict[str, Any],
    hybrid_rrf: Dict[str, Any],
    hybrid_rerank: Dict[str, Any],
    chunks_count: int,
    doc_count: int,
    top_k: int,
    rerank_label: str = "Hybrid RRF+FlashRank",
) -> str:
    """Render a 3-way retrieval ablation table plus per-category evidence recall and MRR."""
    lines = [
        f"Corpus: {doc_count} document(s), {chunks_count} chunk(s), top_k={top_k}",
        "",
        f"| Metric | Dense Only | Hybrid BM25+RRF | {rerank_label} |",
        "|---|---:|---:|---:|",
        f"| Answerable queries | {dense['total']} | {hybrid_rrf['total']} | {hybrid_rerank['total']} |",
        f"| Hit@{top_k} (exact chunk) | {dense['hit_at_k']:.2%} | {hybrid_rrf['hit_at_k']:.2%} | {hybrid_rerank['hit_at_k']:.2%} |",
        f"| Source Doc Recall@{top_k} | {dense['doc_recall_at_k']:.2%} | {hybrid_rrf['doc_recall_at_k']:.2%} | {hybrid_rerank['doc_recall_at_k']:.2%} |",
        f"| All Sources Hit@{top_k} | {dense['all_sources_hit']:.2%} | {hybrid_rrf['all_sources_hit']:.2%} | {hybrid_rerank['all_sources_hit']:.2%} |",
        f"| Evidence Recall@{top_k} | {dense['evidence_recall_at_k']:.2%} | {hybrid_rrf['evidence_recall_at_k']:.2%} | {hybrid_rerank['evidence_recall_at_k']:.2%} |",
        f"| MRR@{top_k} | {dense['mrr']:.4f} | {hybrid_rrf['mrr']:.4f} | {hybrid_rerank['mrr']:.4f} |",
        f"| p50 latency (ms) | {dense['p50_latency_ms']:.1f} | {hybrid_rrf['p50_latency_ms']:.1f} | {hybrid_rerank['p50_latency_ms']:.1f} |",
        f"| p95 latency (ms) | {dense['p95_latency_ms']:.1f} | {hybrid_rrf['p95_latency_ms']:.1f} | {hybrid_rerank['p95_latency_ms']:.1f} |",
    ]

    categories = sorted(
        set(dense.get("by_category", {}))
        | set(hybrid_rrf.get("by_category", {}))
        | set(hybrid_rerank.get("by_category", {}))
    )
    if categories:
        lines.extend(
            [
                "",
                f"| Category (Evidence Recall@{top_k} / MRR@{top_k}) | Dense Only | Hybrid BM25+RRF | {rerank_label} |",
                "|---|---:|---:|---:|",
            ]
        )
        for cat in categories:
            d_cat = dense["by_category"].get(cat, {"evidence_recall_at_k": 0.0, "mrr": 0.0})
            r_cat = hybrid_rrf["by_category"].get(cat, {"evidence_recall_at_k": 0.0, "mrr": 0.0})
            f_cat = hybrid_rerank["by_category"].get(cat, {"evidence_recall_at_k": 0.0, "mrr": 0.0})
            lines.append(
                f"| `{cat}` | {d_cat['evidence_recall_at_k']:.2%} / {d_cat['mrr']:.3f} "
                f"| {r_cat['evidence_recall_at_k']:.2%} / {r_cat['mrr']:.3f} "
                f"| {f_cat['evidence_recall_at_k']:.2%} / {f_cat['mrr']:.3f} |"
            )

    return "\n".join(lines)


def score_keywords(answer: str, expected_keywords: List[str]) -> float:
    """Case-insensitive boundary-aware keyword recall in [0.0, 1.0]. Empty keyword list returns 1.0."""
    if not expected_keywords:
        return 1.0
    lowered = (answer or "").lower()
    hits = 0
    for kw in expected_keywords:
        needle = kw.strip().lower()
        if not needle:
            continue
        pattern = rf"(?<![A-Za-z0-9]){re.escape(needle)}(?![A-Za-z0-9])"
        if re.search(pattern, lowered):
            hits += 1
    return hits / len(expected_keywords)


def detect_abstention(answer: str) -> bool:
    """Detect whether an answer honestly abstains rather than fabricating an answer."""
    lowered = (answer or "").lower()
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)


def percentile(values: List[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a list of floats."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_vals[low])
    weight = rank - low
    return float(sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight)


def compute_eval_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-question evaluation records into summary metrics."""
    if not records:
        return {
            "total": 0,
            "mean_keyword_recall": 0.0,
            "route_accuracy": 0.0,
            "grounding_pass_rate": 0.0,
            "trap_abstention_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    keyword_scores = [float(r["keyword_recall"]) for r in records if not r.get("expect_abstention")]
    route_checks = [bool(r["route_correct"]) for r in records if "route_correct" in r and r["route_correct"] is not None]
    grounding_checks = [r.get("grounding_status") for r in records if r.get("grounding_status") is not None]
    trap_records = [r for r in records if r.get("expect_abstention")]
    latencies = [float(r["latency_ms"]) for r in records]

    grounding_pass = sum(1 for status in grounding_checks if status == "grounded")
    trap_abstained = sum(1 for r in trap_records if r.get("abstained"))

    return {
        "total": len(records),
        "mean_keyword_recall": round(sum(keyword_scores) / len(keyword_scores), 4) if keyword_scores else 0.0,
        "route_accuracy": round(sum(route_checks) / len(route_checks), 4) if route_checks else 0.0,
        "grounding_pass_rate": round(grounding_pass / len(grounding_checks), 4) if grounding_checks else 0.0,
        "trap_abstention_rate": round(trap_abstained / len(trap_records), 4) if trap_records else 0.0,
        "p50_latency_ms": round(percentile(latencies, 50), 2),
        "p95_latency_ms": round(percentile(latencies, 95), 2),
    }


def _route_matches(expected_route: str, actual_method: str, expect_abstention: bool) -> Optional[bool]:
    if expect_abstention:
        return None
    if expected_route == "online":
        return actual_method in {"online", "hybrid"}
    if expected_route == "documents":
        return actual_method == "documents"
    return actual_method == expected_route


def _extract_retry_delay_seconds(exc: Exception, default: float = 35.0) -> float:
    """Parse server-suggested retry delay from 429 / ResourceExhausted messages."""
    text = str(exc)
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE)
    if match:
        return min(120.0, max(1.0, float(match.group(1)) + 2.0))
    match = re.search(r"seconds:\s*(\d+)", text, re.IGNORECASE)
    if match:
        return min(120.0, max(1.0, float(match.group(1)) + 2.0))
    return default


def _is_rate_limit_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "resourceexhausted" in text
        or "resource_exhausted" in text
        or "rate limit" in text
        or "rate-limit" in text
        or "quota exceeded" in text
        or "429" in text
    )


def call_with_rate_limit_retry(
    fn,
    max_retries: int = 6,
    sleep_fn=time.sleep,
):
    """Execute a live LLM call, backing off on 429 / quota-per-minute errors."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= max_retries:
                raise
            wait_s = _extract_retry_delay_seconds(exc, default=min(90.0, 20.0 * (attempt + 1)))
            print(f"  [rate-limit 429] Waiting {wait_s:.1f}s before retry {attempt + 1}/{max_retries}...", flush=True)
            sleep_fn(wait_s)


def run_vanilla_baseline(question: str, retriever: Any, generate_chain: Any) -> Dict[str, Any]:
    """Single-shot retrieve + generate baseline (no graders, no retries, no web fallback)."""
    start = time.perf_counter()
    docs = retriever.invoke(question)
    context = "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in (docs or []))
    answer = generate_chain.invoke({"context": context, "question": question})
    latency_ms = (time.perf_counter() - start) * 1000.0
    return {
        "answer": answer,
        "docs": list(docs or []),
        "search_method": "documents",
        "grounding_status": None,
        "latency_ms": latency_ms,
    }


def format_markdown_table(
    vanilla: Dict[str, Any],
    agentic: Dict[str, Any],
    hybrid_vanilla: Optional[Dict[str, Any]] = None,
) -> str:
    if hybrid_vanilla is None:
        lines = [
            "| Metric | Vanilla RAG | Agentic LangGraph RAG |",
            "|---|---:|---:|",
            f"| Questions evaluated | {vanilla['total']} | {agentic['total']} |",
            f"| Mean keyword recall | {vanilla['mean_keyword_recall']:.2%} | {agentic['mean_keyword_recall']:.2%} |",
            f"| Expected route accuracy | {vanilla['route_accuracy']:.2%} | {agentic['route_accuracy']:.2%} |",
            f"| Grounding pass rate | N/A (no verifier) | {agentic['grounding_pass_rate']:.2%} |",
            f"| Unanswerable trap abstention | {vanilla['trap_abstention_rate']:.2%} | {agentic['trap_abstention_rate']:.2%} |",
            f"| p50 latency (ms) | {vanilla['p50_latency_ms']:.1f} | {agentic['p50_latency_ms']:.1f} |",
            f"| p95 latency (ms) | {vanilla['p95_latency_ms']:.1f} | {agentic['p95_latency_ms']:.1f} |",
        ]
        return "\n".join(lines)

    lines = [
        "| Metric | Dense Vanilla RAG | Hybrid RRF Vanilla RAG | Agentic Hybrid LangGraph RAG |",
        "|---|---:|---:|---:|",
        f"| Questions evaluated | {vanilla['total']} | {hybrid_vanilla['total']} | {agentic['total']} |",
        f"| Mean keyword recall | {vanilla['mean_keyword_recall']:.2%} | {hybrid_vanilla['mean_keyword_recall']:.2%} | {agentic['mean_keyword_recall']:.2%} |",
        f"| Expected route accuracy | {vanilla['route_accuracy']:.2%} | {hybrid_vanilla['route_accuracy']:.2%} | {agentic['route_accuracy']:.2%} |",
        f"| Grounding pass rate | N/A (no verifier) | N/A (no verifier) | {agentic['grounding_pass_rate']:.2%} |",
        f"| Unanswerable trap abstention | {vanilla['trap_abstention_rate']:.2%} | {hybrid_vanilla['trap_abstention_rate']:.2%} | {agentic['trap_abstention_rate']:.2%} |",
        f"| p50 latency (ms) | {vanilla['p50_latency_ms']:.1f} | {hybrid_vanilla['p50_latency_ms']:.1f} | {agentic['p50_latency_ms']:.1f} |",
        f"| p95 latency (ms) | {vanilla['p95_latency_ms']:.1f} | {hybrid_vanilla['p95_latency_ms']:.1f} | {agentic['p95_latency_ms']:.1f} |",
    ]
    return "\n".join(lines)


def _index_corpus(service: Any, doc_paths: Sequence[Path]) -> int:
    total_chunks = 0
    for path in doc_paths:
        res = service.ingest_file_path(str(path))
        total_chunks += res.chunks_added
        print(f"  - Indexed {res.chunks_added} chunk(s) from {res.filename}", flush=True)
    return service.count_chunks() or total_chunks


def _run_retrieval_only_eval(
    dataset: Sequence[Dict[str, Any]],
    service: Any,
    doc_paths: Sequence[Path],
    total_chunks: int,
    top_k: int,
    delay: float,
    max_retries: int,
) -> Dict[str, Any]:
    from src.config import (
        HYBRID_BM25_WEIGHT,
        HYBRID_CANDIDATE_K,
        HYBRID_VECTOR_WEIGHT,
        RERANKER_MODEL,
        RERANKER_PROVIDER,
        RRF_K,
    )
    from src.hybrid_retriever import HybridRetriever

    candidate_k = max(HYBRID_CANDIDATE_K, top_k)
    dense_candidate_retriever = service.get_dense_retriever(k=candidate_k)
    all_docs = service.list_documents()

    # Build both hybrid retrievers once and warm BM25 + optional reranker outside per-query timing.
    rrf_retriever = HybridRetriever(
        dense_retriever=_StaticRetriever([]),
        documents_provider=lambda: all_docs,
        top_k=top_k,
        candidate_k=candidate_k,
        vector_weight=HYBRID_VECTOR_WEIGHT,
        bm25_weight=HYBRID_BM25_WEIGHT,
        rrf_k=RRF_K,
        reranker_provider="none",
    )
    rrf_retriever._get_bm25_index()

    rerank_retriever = HybridRetriever(
        dense_retriever=_StaticRetriever([]),
        documents_provider=lambda: all_docs,
        top_k=top_k,
        candidate_k=candidate_k,
        vector_weight=HYBRID_VECTOR_WEIGHT,
        bm25_weight=HYBRID_BM25_WEIGHT,
        rrf_k=RRF_K,
        reranker_provider=RERANKER_PROVIDER,
        reranker_model=RERANKER_MODEL,
    )
    rerank_retriever._get_bm25_index()
    rerank_mode = rerank_retriever.retrieval_mode
    rerank_label = "Hybrid RRF+FlashRank" if "flashrank" in rerank_mode else f"Hybrid ({rerank_mode})"

    answerable = [item for item in dataset if not item.get("expect_abstention")]
    print(
        f"Running retrieval-only 3-way ablation on {len(answerable)} answerable queries "
        f"(skipping {len(dataset) - len(answerable)} unanswerable traps) | mode={rerank_mode} | candidate_k={candidate_k}",
        flush=True,
    )

    dense_records: List[Dict[str, Any]] = []
    rrf_records: List[Dict[str, Any]] = []
    rerank_records: List[Dict[str, Any]] = []

    for idx, item in enumerate(answerable, start=1):
        question = item["question"]
        exp_sources = item.get("expected_sources", [])
        exp_evidence = item.get("expected_evidence", [])
        print(f"[{idx}/{len(answerable)}] {item['id']} ({item['category']})", flush=True)

        def _fetch_dense():
            t0 = time.perf_counter()
            docs = list(dense_candidate_retriever.invoke(question) or [])
            return docs, (time.perf_counter() - t0) * 1000.0

        dense_candidates, dense_ms = call_with_rate_limit_retry(_fetch_dense, max_retries=max_retries)
        dense_top = dense_candidates[:top_k]

        dense_score = score_retrieval_item(dense_top, exp_sources, exp_evidence)
        dense_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "expect_abstention": False,
                "latency_ms": round(dense_ms, 2),
                **dense_score,
            }
        )

        rrf_retriever.dense_retriever = _StaticRetriever(dense_candidates)
        t1 = time.perf_counter()
        rrf_top = rrf_retriever.invoke(question)
        rrf_overhead_ms = (time.perf_counter() - t1) * 1000.0
        rrf_score = score_retrieval_item(rrf_top, exp_sources, exp_evidence)
        rrf_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "expect_abstention": False,
                "latency_ms": round(dense_ms + rrf_overhead_ms, 2),
                **rrf_score,
            }
        )

        rerank_retriever.dense_retriever = _StaticRetriever(dense_candidates)
        t2 = time.perf_counter()
        rerank_top = rerank_retriever.invoke(question)
        rerank_overhead_ms = (time.perf_counter() - t2) * 1000.0
        rerank_score = score_retrieval_item(rerank_top, exp_sources, exp_evidence)
        rerank_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "expect_abstention": False,
                "latency_ms": round(dense_ms + rerank_overhead_ms, 2),
                **rerank_score,
            }
        )

        if delay > 0 and idx < len(answerable):
            time.sleep(delay)

    dense_summary = compute_retrieval_summary(dense_records)
    rrf_summary = compute_retrieval_summary(rrf_records)
    rerank_summary = compute_retrieval_summary(rerank_records)

    print(
        "\n"
        + format_retrieval_markdown_table(
            dense_summary,
            rrf_summary,
            rerank_summary,
            chunks_count=total_chunks,
            doc_count=len(doc_paths),
            top_k=top_k,
            rerank_label=rerank_label,
        )
    )

    return {
        "mode": "retrieval_only",
        "retrieval_mode": rerank_mode,
        "candidate_k": candidate_k,
        "top_k": top_k,
        "doc_count": len(doc_paths),
        "chunks_indexed": total_chunks,
        "dense_summary": dense_summary,
        "hybrid_rrf_summary": rrf_summary,
        "hybrid_rerank_summary": rerank_summary,
        "dense_records": dense_records,
        "hybrid_rrf_records": rrf_records,
        "hybrid_rerank_records": rerank_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Vanilla RAG vs. Agentic LangGraph RAG.")
    parser.add_argument("--dataset", default=str(ROOT_DIR / "eval" / "golden_dataset.json"))
    parser.add_argument("--doc", default=str(ROOT_DIR / "eval" / "sample_docs" / "architecture_notes.md"))
    parser.add_argument("--docs-dir", default="", help="Directory of multiple documents to index (overrides --doc).")
    parser.add_argument("--chunk-size", type=int, default=0, help="Override CHUNK_SIZE for eval indexing (0 = config default).")
    parser.add_argument("--chunk-overlap", type=int, default=-1, help="Override CHUNK_OVERLAP for eval indexing (-1 = config default).")
    parser.add_argument("--top-k", type=int, default=0, help="Override RETRIEVAL_TOP_K for eval (0 = config default).")
    parser.add_argument("--retrieval-only", action="store_true", help="Benchmark Dense vs. BM25+RRF vs. RRF+Reranker with zero chat LLM calls.")
    parser.add_argument("--output", default=str(ROOT_DIR / "eval" / "results.json"))
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N questions (0 = all).")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to sleep between questions (helps avoid free-tier RPM limits).")
    parser.add_argument("--max-retries", type=int, default=6, help="Max retries on 429 / ResourceExhausted errors.")
    args = parser.parse_args()

    from src.chains.llm import get_active_provider_or_none
    from src.config import CHUNK_OVERLAP, CHUNK_SIZE, RETRIEVAL_TOP_K, SUPPORTED_EXTENSIONS

    provider = get_active_provider_or_none()
    if provider is None:
        print(
            "ERROR: GOOGLE_API_KEY (free tier) or OPENAI_API_KEY is required to run live evaluation. "
            "No metrics were generated.",
            file=sys.stderr,
        )
        return 1
    print(f"Running live evaluation with provider: {provider}")

    from src.document_processor import IngestionService

    doc_paths = collect_doc_paths(
        doc_path=args.doc,
        docs_dir=args.docs_dir or None,
        allowed_extensions=SUPPORTED_EXTENSIONS,
    )
    chunk_size = args.chunk_size if args.chunk_size > 0 else CHUNK_SIZE
    chunk_overlap = args.chunk_overlap if args.chunk_overlap >= 0 else CHUNK_OVERLAP
    top_k = args.top_k if args.top_k > 0 else RETRIEVAL_TOP_K

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit > 0:
        dataset = dataset[: args.limit]

    with tempfile.TemporaryDirectory(prefix="researchmind_eval_") as tmp_dir:
        service = IngestionService(
            persist_dir=tmp_dir,
            collection_name="eval-chroma",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
        )
        print(f"Indexing {len(doc_paths)} document(s) (chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, top_k={top_k})...")
        total_chunks = _index_corpus(service, doc_paths)
        print(f"Total indexed chunks: {total_chunks}")

        if args.retrieval_only:
            payload = {
                "dataset": args.dataset,
                "corpus": args.docs_dir or args.doc,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "provider": provider,
                **_run_retrieval_only_eval(
                    dataset=dataset,
                    service=service,
                    doc_paths=doc_paths,
                    total_chunks=total_chunks,
                    top_k=top_k,
                    delay=args.delay,
                    max_retries=args.max_retries,
                ),
            }
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nSaved retrieval evaluation results to {output_path}")
            return 0

        from src.chains.generate_answer import get_generate_chain
        from src.rag_workflow import RAGPipeline

        dense_retriever = service.get_dense_retriever(k=top_k)
        hybrid_retriever = service.get_retriever(k=top_k, hybrid=True)
        generate_chain = get_generate_chain()
        pipeline = RAGPipeline(retriever=hybrid_retriever, generate_chain=generate_chain)

        vanilla_records: List[Dict[str, Any]] = []
        hybrid_vanilla_records: List[Dict[str, Any]] = []
        agentic_records: List[Dict[str, Any]] = []
        has_retrieval_labels = any(
            item.get("expected_sources") or item.get("expected_evidence") for item in dataset
        )

        for idx, item in enumerate(dataset, start=1):
            question = item["question"]
            expected_keywords = item.get("expected_keywords", [])
            expected_sources = item.get("expected_sources", [])
            expected_evidence = item.get("expected_evidence", [])
            expected_route = item.get("expected_route", "documents")
            expect_abstention = bool(item.get("expect_abstention", False))

            print(f"[{idx}/{len(dataset)}] {item['id']} ({item['category']})", flush=True)

            v_res = call_with_rate_limit_retry(
                lambda: run_vanilla_baseline(question, dense_retriever, generate_chain),
                max_retries=args.max_retries,
            )
            v_rec = {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "answer": v_res["answer"],
                "search_method": v_res["search_method"],
                "retrieval_mode": "dense",
                "grounding_status": None,
                "keyword_recall": score_keywords(v_res["answer"], expected_keywords),
                "route_correct": _route_matches(expected_route, v_res["search_method"], expect_abstention),
                "expect_abstention": expect_abstention,
                "abstained": detect_abstention(v_res["answer"]),
                "latency_ms": round(v_res["latency_ms"], 2),
            }
            if has_retrieval_labels and not expect_abstention:
                v_rec.update(score_retrieval_item(v_res["docs"], expected_sources, expected_evidence))
            vanilla_records.append(v_rec)

            h_res = call_with_rate_limit_retry(
                lambda: run_vanilla_baseline(question, hybrid_retriever, generate_chain),
                max_retries=args.max_retries,
            )
            h_rec = {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "answer": h_res["answer"],
                "search_method": h_res["search_method"],
                "retrieval_mode": getattr(hybrid_retriever, "retrieval_mode", "hybrid_rrf"),
                "grounding_status": None,
                "keyword_recall": score_keywords(h_res["answer"], expected_keywords),
                "route_correct": _route_matches(expected_route, h_res["search_method"], expect_abstention),
                "expect_abstention": expect_abstention,
                "abstained": detect_abstention(h_res["answer"]),
                "latency_ms": round(h_res["latency_ms"], 2),
            }
            if has_retrieval_labels and not expect_abstention:
                h_rec.update(score_retrieval_item(h_res["docs"], expected_sources, expected_evidence))
            hybrid_vanilla_records.append(h_rec)

            def _run_agentic():
                t0 = time.perf_counter()
                res = pipeline.process_question(question)
                return res, (time.perf_counter() - t0) * 1000.0

            a_state, a_latency = call_with_rate_limit_retry(_run_agentic, max_retries=args.max_retries)
            a_answer = a_state.get("solution", "")
            a_method = a_state.get("search_method", "documents")
            agentic_records.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": question,
                    "answer": a_answer,
                    "search_method": a_method,
                    "retrieval_mode": a_state.get("retrieval_mode"),
                    "grounding_status": a_state.get("grounding_status"),
                    "generation_attempts": a_state.get("generation_attempts", 0),
                    "web_search_attempts": a_state.get("web_search_attempts", 0),
                    "keyword_recall": score_keywords(a_answer, expected_keywords),
                    "route_correct": _route_matches(expected_route, a_method, expect_abstention),
                    "expect_abstention": expect_abstention,
                    "abstained": detect_abstention(a_answer),
                    "latency_ms": round(a_latency, 2),
                }
            )

            if args.delay > 0 and idx < len(dataset):
                time.sleep(args.delay)

    vanilla_summary = compute_eval_summary(vanilla_records)
    hybrid_vanilla_summary = compute_eval_summary(hybrid_vanilla_records)
    agentic_summary = compute_eval_summary(agentic_records)

    payload = {
        "dataset": args.dataset,
        "corpus": args.docs_dir or args.doc,
        "doc_count": len(doc_paths),
        "chunks_indexed": total_chunks,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "retrieval_mode": getattr(hybrid_retriever, "retrieval_mode", "hybrid_rrf"),
        "tavily_configured": bool(os.getenv("TAVILY_API_KEY")),
        "vanilla_summary": vanilla_summary,
        "hybrid_vanilla_summary": hybrid_vanilla_summary,
        "agentic_summary": agentic_summary,
        "vanilla_records": vanilla_records,
        "hybrid_vanilla_records": hybrid_vanilla_records,
        "agentic_records": agentic_records,
    }
    if has_retrieval_labels:
        payload["dense_retrieval_summary"] = compute_retrieval_summary(vanilla_records)
        payload["hybrid_retrieval_summary"] = compute_retrieval_summary(hybrid_vanilla_records)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + format_markdown_table(vanilla_summary, agentic_summary, hybrid_vanilla_summary))
    print(f"\nSaved full evaluation results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
