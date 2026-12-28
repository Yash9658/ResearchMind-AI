"""Unit tests for the reproducible golden evaluation dataset and scoring helpers."""
import json
from pathlib import Path

from eval.run_eval import (
    call_with_rate_limit_retry,
    collect_doc_paths,
    compute_eval_summary,
    compute_retrieval_summary,
    detect_abstention,
    format_markdown_table,
    format_retrieval_markdown_table,
    percentile,
    score_keywords,
    score_retrieval_item,
)

ROOT = Path(__file__).resolve().parent.parent


def test_golden_dataset_schema_and_counts():
    dataset_path = ROOT / "eval" / "golden_dataset.json"
    items = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert len(items) == 30
    ids = [item["id"] for item in items]
    assert len(set(ids)) == 30

    categories = {}
    for item in items:
        assert item["question"].strip()
        assert item["expected_route"] in {"documents", "online"}
        assert isinstance(item["expected_keywords"], list)
        assert isinstance(item["expect_abstention"], bool)
        categories[item["category"]] = categories.get(item["category"], 0) + 1

    assert categories == {
        "in_doc_factual": 14,
        "multi_section_synthesis": 6,
        "web_fallback": 5,
        "unanswerable_trap": 5,
    }


def test_scoring_helpers():
    assert score_keywords("Chunk size is 1000 with overlap 100", ["1000", "100"]) == 1.0
    assert score_keywords("Chunk size is 1000", ["1000", "100"]) == 0.5
    assert score_keywords("Model is gpt-4o-mini at temperature 0.0.", ["gpt-4o-mini", "0"]) == 1.0
    assert score_keywords("Uses SHA-256 hashing and python:3.12-slim.", ["sha-256", "python:3.12-slim"]) == 1.0
    assert score_keywords("Port is 8000.", ["8"]) == 0.0
    assert score_keywords("anything", []) == 1.0

    assert detect_abstention("I could not find this detail in the document.")
    assert detect_abstention("That pricing tier is not mentioned.")
    assert detect_abstention("There is no mention of Kubernetes in the provided document.")
    assert detect_abstention("The architecture notes do not mention billing.")
    assert not detect_abstention("The enterprise tier costs $99/month.")

    assert percentile([], 50) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0


def test_compute_eval_summary_and_markdown_table():
    records = [
        {
            "keyword_recall": 1.0,
            "route_correct": True,
            "grounding_status": "grounded",
            "expect_abstention": False,
            "abstained": False,
            "latency_ms": 100.0,
        },
        {
            "keyword_recall": 0.5,
            "route_correct": False,
            "grounding_status": "ungrounded_max_retries",
            "expect_abstention": False,
            "abstained": False,
            "latency_ms": 200.0,
        },
        {
            "keyword_recall": 1.0,
            "route_correct": None,
            "grounding_status": "insufficient_context",
            "expect_abstention": True,
            "abstained": True,
            "latency_ms": 300.0,
        },
    ]
    summary = compute_eval_summary(records)
    assert summary["total"] == 3
    assert summary["mean_keyword_recall"] == 0.75
    assert summary["route_accuracy"] == 0.5
    assert summary["grounding_pass_rate"] == round(1 / 3, 4)
    assert summary["trap_abstention_rate"] == 1.0
    assert summary["p50_latency_ms"] == 200.0
    assert summary["p95_latency_ms"] == 290.0

    table = format_markdown_table(summary, summary)
    assert "| Metric | Vanilla RAG | Agentic LangGraph RAG |" in table
    assert "Mean keyword recall" in table

    table_3way = format_markdown_table(summary, summary, summary)
    assert "| Metric | Dense Vanilla RAG | Hybrid RRF Vanilla RAG | Agentic Hybrid LangGraph RAG |" in table_3way


def test_call_with_rate_limit_retry_backs_off_and_succeeds():
    waits = []
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("429 ResourceExhausted: Please retry in 12.5s.")
        return "ok"

    result = call_with_rate_limit_retry(flaky, max_retries=3, sleep_fn=waits.append)
    assert result == "ok"
    assert calls["n"] == 2
    assert waits == [14.5]


def test_multidoc_corpus_and_golden_dataset_integrity():
    docs_dir = ROOT / "eval" / "sample_docs" / "multidoc"
    doc_paths = collect_doc_paths(docs_dir=str(docs_dir), allowed_extensions=["md", "txt"])
    assert len(doc_paths) == 10

    docs_by_name = {path.name: path.read_text(encoding="utf-8").lower() for path in doc_paths}
    dataset = json.loads((ROOT / "eval" / "golden_multidoc.json").read_text(encoding="utf-8"))
    assert len(dataset) == 30
    ids = [item["id"] for item in dataset]
    assert len(set(ids)) == 30

    categories = {}
    for item in dataset:
        assert item["question"].strip()
        assert item["expected_route"] == "documents"
        assert isinstance(item["expected_sources"], list)
        assert isinstance(item["expected_evidence"], list)
        assert isinstance(item["expected_keywords"], list)
        assert isinstance(item["expect_abstention"], bool)
        categories[item["category"]] = categories.get(item["category"], 0) + 1

        if item["expect_abstention"]:
            assert item["expected_sources"] == []
            assert item["expected_evidence"] == []
            continue

        assert item["expected_sources"], f"{item['id']} missing expected_sources"
        assert item["expected_evidence"], f"{item['id']} missing expected_evidence"
        for src in item["expected_sources"]:
            assert src in docs_by_name, f"{item['id']} references missing file {src}"

        combined_sources = "\n\n".join(docs_by_name[src] for src in item["expected_sources"])
        for ev in item["expected_evidence"]:
            assert ev.lower() in combined_sources, (
                f"{item['id']} evidence '{ev}' not found in {item['expected_sources']}"
            )

    assert categories == {
        "exact_identifier": 10,
        "semantic_paraphrase": 8,
        "cross_doc_synthesis": 6,
        "unanswerable_trap": 6,
    }


def test_retrieval_scoring_summary_and_table():
    from types import SimpleNamespace

    docs = [
        SimpleNamespace(
            page_content="Unrelated distractor mentioning Redis retries.",
            metadata={"original_filename": "07_notification_service_design.md"},
        ),
        SimpleNamespace(
            page_content="Debug ERR_AUTH_4017 via Redis key auth:jwks:version.",
            metadata={"original_filename": "01_auth_and_rbac_runbook.md"},
        ),
        SimpleNamespace(
            page_content="API v4.1.5 explains when ERR_AUTH_4017 was manually revoked.",
            metadata={"original_filename": "06_api_release_notes_v4.md"},
        ),
    ]

    item_score = score_retrieval_item(
        docs,
        expected_sources=["01_auth_and_rbac_runbook.md", "06_api_release_notes_v4.md"],
        expected_evidence=["auth:jwks:version", "manually revoked"],
    )
    assert item_score["doc_recall_at_k"] == 1.0
    assert item_score["all_sources_hit"] == 1.0
    assert item_score["evidence_recall_at_k"] == 1.0
    assert item_score["hit_at_k"] == 1.0
    assert item_score["mrr"] == 0.5

    records = [
        {
            "category": "exact_identifier",
            "expect_abstention": False,
            "latency_ms": 12.0,
            **item_score,
        },
        {
            "category": "semantic_paraphrase",
            "expect_abstention": False,
            "latency_ms": 20.0,
            "doc_recall_at_k": 0.0,
            "all_sources_hit": 0.0,
            "evidence_recall_at_k": 0.5,
            "hit_at_k": 0.0,
            "mrr": 0.0,
        },
        {
            "category": "unanswerable_trap",
            "expect_abstention": True,
            "latency_ms": 999.0,
            "doc_recall_at_k": 0.0,
            "all_sources_hit": 0.0,
            "evidence_recall_at_k": 0.0,
            "hit_at_k": 0.0,
            "mrr": 0.0,
        },
    ]
    summary = compute_retrieval_summary(records)
    assert summary["total"] == 2
    assert summary["hit_at_k"] == 0.5
    assert summary["doc_recall_at_k"] == 0.5
    assert summary["evidence_recall_at_k"] == 0.75
    assert summary["mrr"] == 0.25
    assert summary["p50_latency_ms"] == 16.0
    assert set(summary["by_category"]) == {"exact_identifier", "semantic_paraphrase"}

    table = format_retrieval_markdown_table(
        summary,
        summary,
        summary,
        chunks_count=26,
        doc_count=10,
        top_k=4,
    )
    assert "Corpus: 10 document(s), 26 chunk(s), top_k=4" in table
    assert "| Metric | Dense Only | Hybrid BM25+RRF | Hybrid RRF+FlashRank |" in table
    assert "`exact_identifier`" in table
