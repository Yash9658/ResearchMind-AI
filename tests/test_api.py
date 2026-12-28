"""FastAPI endpoint and SSE streaming tests using TestClient and fakes."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("dotenv")

from fastapi.testclient import TestClient

from api import create_app
from src.document_processor import IngestionResult


class FakeLoader:
    def is_supported_format(self, name: str) -> bool:
        return Path(name).suffix.lstrip(".").lower() in {"md", "txt", "pdf"}

    def get_file_extension(self, name: str) -> str:
        return Path(name).suffix.lstrip(".").lower()


class FakeIngestionService:
    def __init__(self):
        self.loader = FakeLoader()
        self.hashes = set()
        self.total_chunks = 0
        self.cleared = False

    def count_chunks(self) -> int:
        return self.total_chunks

    def ingest_bytes(self, content: bytes, filename: str, mime_type: str = "application/octet-stream"):
        digest = f"sha-{len(content)}-{hash(content)}"
        if digest in self.hashes:
            return IngestionResult(
                filename=filename,
                content_hash=digest,
                chunks_added=0,
                skipped_duplicate=True,
                total_chunks_in_store=self.total_chunks,
            )
        self.hashes.add(digest)
        self.total_chunks += 3
        return IngestionResult(
            filename=filename,
            content_hash=digest,
            chunks_added=3,
            skipped_duplicate=False,
            total_chunks_in_store=self.total_chunks,
        )

    def clear(self) -> None:
        self.hashes.clear()
        self.total_chunks = 0
        self.cleared = True


class FakeEvalModel:
    def __init__(self, payload):
        self._payload = payload

    def model_dump(self):
        return dict(self._payload)


class FakePipeline:
    def __init__(self, should_fail: bool = False):
        self.should_fail = should_fail

    def process_question(self, question: str):
        if self.should_fail:
            raise RuntimeError("boom")
        return {
            "solution": f"Grounded answer for: {question}",
            "search_method": "documents",
            "grounding_status": "grounded",
            "citations": [{"source_type": "document", "source": "notes.md", "chunk_id": 0}],
            "document_evaluations": [FakeEvalModel({"score": "yes", "relevance_score": 0.9})],
            "document_relevance_score": FakeEvalModel({"binary_score": True, "confidence": 0.95}),
            "question_relevance_score": FakeEvalModel({"binary_score": True, "relevance_score": 0.93}),
            "generation_attempts": 1,
            "web_search_attempts": 0,
        }

    def stream_question(self, question: str):
        if self.should_fail:
            raise RuntimeError("stream boom")
        for node in ("retrieve", "grade_documents", "generate_answer", "verify_answer"):
            yield {
                "event": "node",
                "node": node,
                "search_method": "documents",
                "grounding_status": "grounded" if node == "verify_answer" else None,
                "generation_attempts": 1 if node in {"generate_answer", "verify_answer"} else 0,
                "web_search_attempts": 0,
            }
        yield {"event": "final", "result": self.process_question(question)}


def _parse_sse(raw: str):
    events = []
    for block in raw.strip().split("\n\n"):
        event_name = None
        data_line = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data_line = line[len("data: "):].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def test_root_redirects_to_docs():
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline())
    client = TestClient(app)

    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == "/docs"


def test_health_and_formats_endpoints():
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline())
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] == 0
    assert body["supported_format_count"] == 15
    assert body["llm_provider"] in {"gemini", "openai", "unconfigured"}
    assert "gemini_configured" in body
    assert "hybrid_search_enabled" in body
    assert "reranker_provider" in body

    formats = client.get("/formats")
    assert formats.status_code == 200
    assert formats.json()["count"] == 15
    assert "pdf" in formats.json()["extensions"]


def test_ingest_validation_dedup_and_delete():
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline())
    client = TestClient(app)

    bad = client.post("/ingest", files={"file": ("malware.exe", b"abc", "application/octet-stream")})
    assert bad.status_code == 400

    empty = client.post("/ingest", files={"file": ("empty.txt", b"", "text/plain")})
    assert empty.status_code == 400

    first = client.post("/ingest", files={"file": ("notes.md", b"hello world", "text/markdown")})
    assert first.status_code == 200
    assert first.json()["chunks_added"] == 3
    assert first.json()["skipped_duplicate"] is False

    dup = client.post("/ingest", files={"file": ("copy.md", b"hello world", "text/markdown")})
    assert dup.status_code == 200
    assert dup.json()["chunks_added"] == 0
    assert dup.json()["skipped_duplicate"] is True
    assert dup.json()["total_chunks_in_store"] == 3

    deleted = client.delete("/index")
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "cleared", "indexed_chunks": 0}
    assert service.cleared


def test_ingest_enforces_max_upload_size(monkeypatch):
    import api as api_module

    monkeypatch.setattr(api_module, "MAX_UPLOAD_MB", 1)
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline())
    client = TestClient(app)

    oversized = b"x" * (1024 * 1024 + 10)
    resp = client.post("/ingest", files={"file": ("big.txt", oversized, "text/plain")})
    assert resp.status_code == 413


def test_query_validation_and_response_shape():
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline())
    client = TestClient(app)

    blank = client.post("/query", json={"question": "   "})
    assert blank.status_code == 422

    ok = client.post("/query", json={"question": "What is ResearchMind-AI?"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["search_method"] == "documents"
    assert "retrieval_mode" in body
    assert body["grounding_status"] == "grounded"
    assert body["generation_attempts"] == 1
    assert body["evaluations"]["document_relevance_score"]["binary_score"] is True
    assert isinstance(body["latency_ms"], float)


def test_query_stream_emits_sse_node_and_final_events():
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline())
    client = TestClient(app)

    resp = client.post("/query/stream", json={"question": "Explain SSE"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    assert [e[0] for e in events] == ["node", "node", "node", "node", "final"]
    assert [e[1]["node"] for e in events[:4]] == ["retrieve", "grade_documents", "generate_answer", "verify_answer"]
    assert events[-1][1]["grounding_status"] == "grounded"


def test_query_stream_emits_error_event_on_failure():
    service = FakeIngestionService()
    app = create_app(ingestion_service=service, pipeline_factory=lambda: FakePipeline(should_fail=True))
    client = TestClient(app)

    resp = client.post("/query/stream", json={"question": "Trigger error"})
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events == [("error", {"error": "Streaming query execution failed."})]
