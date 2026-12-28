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
from typing import Any, Dict, List, Optional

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


def run_vanilla_baseline(question: str, retriever: Any, generate_chain: Any) -> Dict[str, Any]:
    """Single-shot retrieve + generate baseline (no graders, no retries, no web fallback)."""
    start = time.perf_counter()
    docs = retriever.invoke(question)
    context = "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in (docs or []))
    answer = generate_chain.invoke({"context": context, "question": question})
    latency_ms = (time.perf_counter() - start) * 1000.0
    return {
        "answer": answer,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Vanilla RAG vs. Agentic LangGraph RAG.")
    parser.add_argument("--dataset", default=str(ROOT_DIR / "eval" / "golden_dataset.json"))
    parser.add_argument("--doc", default=str(ROOT_DIR / "eval" / "sample_docs" / "architecture_notes.md"))
    parser.add_argument("--output", default=str(ROOT_DIR / "eval" / "results.json"))
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N questions (0 = all).")
    args = parser.parse_args()

    from src.chains.llm import get_active_provider_or_none

    provider = get_active_provider_or_none()
    if provider is None:
        print(
            "ERROR: GOOGLE_API_KEY (free tier) or OPENAI_API_KEY is required to run live evaluation. "
            "No metrics were generated.",
            file=sys.stderr,
        )
        return 1
    print(f"Running live evaluation with provider: {provider}")

    from src.chains.generate_answer import get_generate_chain
    from src.document_processor import IngestionService
    from src.rag_workflow import RAGPipeline

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit > 0:
        dataset = dataset[: args.limit]

    with tempfile.TemporaryDirectory(prefix="researchmind_eval_") as tmp_dir:
        service = IngestionService(persist_dir=tmp_dir, collection_name="eval-chroma")
        ingest_res = service.ingest_file_path(args.doc)
        print(f"Indexed {ingest_res.chunks_added} chunk(s) from {ingest_res.filename}")

        dense_retriever = service.get_dense_retriever()
        hybrid_retriever = service.get_retriever(hybrid=True)
        generate_chain = get_generate_chain()
        pipeline = RAGPipeline(retriever=hybrid_retriever, generate_chain=generate_chain)

        vanilla_records: List[Dict[str, Any]] = []
        hybrid_vanilla_records: List[Dict[str, Any]] = []
        agentic_records: List[Dict[str, Any]] = []

        for idx, item in enumerate(dataset, start=1):
            question = item["question"]
            expected_keywords = item.get("expected_keywords", [])
            expected_route = item.get("expected_route", "documents")
            expect_abstention = bool(item.get("expect_abstention", False))

            print(f"[{idx}/{len(dataset)}] {item['id']} ({item['category']})")

            v_res = run_vanilla_baseline(question, dense_retriever, generate_chain)
            vanilla_records.append(
                {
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
            )

            h_res = run_vanilla_baseline(question, hybrid_retriever, generate_chain)
            hybrid_vanilla_records.append(
                {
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
            )

            start = time.perf_counter()
            a_state = pipeline.process_question(question)
            a_latency = (time.perf_counter() - start) * 1000.0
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

    vanilla_summary = compute_eval_summary(vanilla_records)
    hybrid_vanilla_summary = compute_eval_summary(hybrid_vanilla_records)
    agentic_summary = compute_eval_summary(agentic_records)

    payload = {
        "dataset": args.dataset,
        "corpus": args.doc,
        "retrieval_mode": getattr(hybrid_retriever, "retrieval_mode", "hybrid_rrf"),
        "tavily_configured": bool(os.getenv("TAVILY_API_KEY")),
        "vanilla_summary": vanilla_summary,
        "hybrid_vanilla_summary": hybrid_vanilla_summary,
        "agentic_summary": agentic_summary,
        "vanilla_records": vanilla_records,
        "hybrid_vanilla_records": hybrid_vanilla_records,
        "agentic_records": agentic_records,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + format_markdown_table(vanilla_summary, agentic_summary, hybrid_vanilla_summary))
    print(f"\nSaved full evaluation results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
