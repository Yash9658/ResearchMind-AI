"""Tests for bounded, Streamlit-free LangGraph RAGPipeline."""
from types import SimpleNamespace

import pytest

pytest.importorskip("dotenv")

from src.rag_workflow import RAGPipeline, default_web_search, extract_citations


class FakeChain:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def invoke(self, payload):
        self.calls += 1
        return self.handler(payload, self.calls)


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.calls = 0

    def invoke(self, question):
        self.calls += 1
        return list(self.docs)


def _doc(text, source="guide.md", chunk_id=0, **extra):
    metadata = {"original_filename": source, "chunk_id": chunk_id, **extra}
    return SimpleNamespace(page_content=text, metadata=metadata)


def test_chains_import_lazily_without_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import src.chains.document_relevance as dr
    import src.chains.evaluate as ev
    import src.chains.generate_answer as ga
    import src.chains.question_relevance as qr

    assert hasattr(dr, "DocumentRelevance")
    assert hasattr(ev, "EvaluateDocs")
    assert hasattr(ga, "get_generate_chain")
    assert hasattr(qr, "QuestionRelevance")


def test_extract_citations_deduplicates_entries():
    docs = [
        _doc("a", source="paper.pdf", chunk_id=0),
        _doc("a dup", source="paper.pdf", chunk_id=0),
        _doc("web", source="https://example.com", chunk_id=None, source_type="web", url="https://example.com"),
    ]
    citations = extract_citations(docs)
    assert len(citations) == 2
    assert citations[0] == {"source_type": "document", "source": "paper.pdf", "chunk_id": 0}
    assert citations[1]["source_type"] == "web"
    assert citations[1]["url"] == "https://example.com"


def test_default_web_search_returns_empty_without_tavily_key(monkeypatch):
    pytest.importorskip("langchain_core")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert default_web_search("latest python release") == []


def test_relevant_documents_stay_on_documents_route_and_persist_evals():
    pytest.importorskip("langgraph")
    web_calls = []
    eval_obj = SimpleNamespace(score="yes", relevance_score=0.95, coverage_assessment="full", missing_information="")
    doc_rel = SimpleNamespace(binary_score=True, confidence=0.92, reasoning="grounded")
    q_rel = SimpleNamespace(binary_score=True, relevance_score=0.94, completeness="complete", reasoning="answers")

    pipeline = RAGPipeline(
        retriever=FakeRetriever([_doc("Chunk size is 1000 tokens.", chunk_id=1)]),
        evaluate_chain=FakeChain(lambda p, n: eval_obj),
        generate_chain=FakeChain(lambda p, n: "Chunk size is 1000 tokens."),
        doc_relevance_chain=FakeChain(lambda p, n: doc_rel),
        question_relevance_chain=FakeChain(lambda p, n: q_rel),
        web_search_fn=lambda q, k: web_calls.append(q) or [],
    )
    result = pipeline.process_question("What is the chunk size?")

    assert result["search_method"] == "documents"
    assert result["grounding_status"] == "grounded"
    assert result["generation_attempts"] == 1
    assert result["web_search_attempts"] == 0
    assert result["document_relevance_score"] is doc_rel
    assert result["question_relevance_score"] is q_rel
    assert len(result["document_evaluations"]) == 1
    assert web_calls == []


def test_irrelevant_docs_trigger_web_fallback():
    pytest.importorskip("langgraph")
    pipeline = RAGPipeline(
        retriever=FakeRetriever([_doc("Unrelated chunk about cooking.")]),
        evaluate_chain=FakeChain(lambda p, n: SimpleNamespace(score="no")),
        generate_chain=FakeChain(lambda p, n: "Python was created by Guido van Rossum."),
        doc_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=True)),
        question_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=True)),
        web_search_fn=lambda q, k: [_doc("Guido created Python.", source="https://python.org", source_type="web", url="https://python.org")],
    )
    result = pipeline.process_question("Who created Python?")

    assert result["search_method"] == "online"
    assert result["web_search_attempts"] == 1
    assert result["grounding_status"] == "grounded"
    assert any(c["source_type"] == "web" for c in result["citations"])


def test_partial_relevance_without_web_results_reverts_to_documents():
    pipeline = RAGPipeline(
        retriever=FakeRetriever([]),
        web_search_fn=lambda q, k: [],
    )
    state = {
        "question": "q",
        "documents": [_doc("kept")],
        "search_method": "hybrid",
        "web_search_attempts": 0,
    }
    update = pipeline._search_online(state)
    assert update["search_method"] == "documents"
    assert update["online_search"] is False
    assert update["web_search_attempts"] == 1


def test_bounded_generation_retry_prevents_infinite_loop():
    pytest.importorskip("langgraph")
    gen_chain = FakeChain(lambda p, n: f"Draft {n}")
    pipeline = RAGPipeline(
        retriever=FakeRetriever([_doc("Factual context.")]),
        evaluate_chain=FakeChain(lambda p, n: SimpleNamespace(score="yes")),
        generate_chain=gen_chain,
        doc_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=False, reasoning="hallucinated")),
        question_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=True)),
        web_search_fn=lambda q, k: [],
        max_generation_retries=2,
    )
    result = pipeline.process_question("Tell me something")

    assert gen_chain.calls == 3  # 1 initial + 2 retries
    assert result["generation_attempts"] == 3
    assert result["grounding_status"] == "ungrounded_max_retries"
    assert result["document_relevance_score"].binary_score is False


def test_empty_context_abstains_cleanly():
    pytest.importorskip("langgraph")
    pipeline = RAGPipeline(
        retriever=FakeRetriever([]),
        web_search_fn=lambda q, k: [],
    )
    result = pipeline.process_question("Unknown question")

    assert result["grounding_status"] == "insufficient_context"
    assert "could not find" in result["solution"].lower()
    assert result["citations"] == []


def test_partial_relevance_stays_on_documents_route_without_web_call():
    """Dropping one irrelevant chunk must NOT trigger eager Tavily web fallback."""
    pipeline = RAGPipeline(
        retriever=FakeRetriever([_doc("Relevant chunk about chunk size 1000."), _doc("Off-topic chunk.", chunk_id=1)]),
        evaluate_chain=FakeChain(
            lambda p, n: SimpleNamespace(score="yes") if "1000" in p["document"] else SimpleNamespace(score="no")
        ),
        web_search_fn=lambda q, k: (_ for _ in ()).throw(AssertionError("web search should not run")),
    )
    state = {
        "question": "What is the chunk size?",
        "documents": [_doc("Relevant chunk about chunk size 1000."), _doc("Off-topic chunk.", chunk_id=1)],
        "online_search": False,
        "web_search_attempts": 0,
    }
    update = pipeline._evaluate(state)
    assert len(update["documents"]) == 1
    assert update["online_search"] is False
    assert update["search_method"] == "documents"
    assert pipeline._route_after_grading({**state, **update}) == "generate_answer"


def test_partial_relevance_escalates_to_hybrid_only_if_verify_finds_not_addressed():
    pytest.importorskip("langgraph")
    web_calls = []
    q_scores = [False, True]
    pipeline = RAGPipeline(
        retriever=FakeRetriever([_doc("Relevant header.", chunk_id=0), _doc("Off-topic chunk.", chunk_id=1)]),
        evaluate_chain=FakeChain(
            lambda p, n: SimpleNamespace(score="yes") if "header" in p["document"] else SimpleNamespace(score="no")
        ),
        generate_chain=FakeChain(lambda p, n: f"Draft {n}"),
        doc_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=True)),
        question_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=q_scores[n - 1])),
        web_search_fn=lambda q, k: (
            web_calls.append(q)
            or [_doc("Web answer.", source="https://example.com", source_type="web", url="https://example.com")]
        ),
    )
    result = pipeline.process_question("Question needing web supplementation")

    assert result["search_method"] == "hybrid"
    assert result["web_search_attempts"] == 1
    assert result["grounding_status"] == "grounded"
    assert len(web_calls) == 1


def test_stream_question_emits_node_events_then_final():
    pytest.importorskip("langgraph")
    pipeline = RAGPipeline(
        retriever=FakeRetriever([_doc("FastAPI serves SSE streams.")]),
        evaluate_chain=FakeChain(lambda p, n: SimpleNamespace(score="yes")),
        generate_chain=FakeChain(lambda p, n: "FastAPI serves SSE streams."),
        doc_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=True)),
        question_relevance_chain=FakeChain(lambda p, n: SimpleNamespace(binary_score=True)),
        web_search_fn=lambda q, k: [],
    )
    events = list(pipeline.stream_question("How does FastAPI stream?"))
    node_events = [e for e in events if e["event"] == "node"]
    assert [e["node"] for e in node_events] == ["retrieve", "grade_documents", "generate_answer", "verify_answer"]
    assert all("retrieval_mode" in e for e in node_events)
    assert events[-1]["event"] == "final"
    assert events[-1]["result"]["grounding_status"] == "grounded"
