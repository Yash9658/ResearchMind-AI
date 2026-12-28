"""FastAPI service exposing ResearchMind-AI ingestion, Q&A, and SSE streaming."""
import json
import logging
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from src.chains.llm import get_active_model_name, get_active_provider_or_none, get_google_api_key
from src.config import (
    CORS_ORIGINS,
    HYBRID_SEARCH_ENABLED,
    MAX_UPLOAD_MB,
    RERANKER_PROVIDER,
    SUPPORTED_EXTENSIONS,
)
from src.document_processor import IngestionService
from src.multimodal_loader import sanitize_filename
from src.rag_workflow import RAGPipeline

logger = logging.getLogger(__name__)


def _serialize_model(value: Any) -> Any:
    """Convert Pydantic models (or plain dicts) into JSON-serializable structures."""
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return value


def _build_query_payload(result: Dict[str, Any], latency_ms: float) -> Dict[str, Any]:
    doc_evals = [_serialize_model(item) for item in (result.get("document_evaluations") or [])]
    return {
        "answer": result.get("solution", ""),
        "search_method": result.get("search_method") or "documents",
        "retrieval_mode": result.get("retrieval_mode"),
        "grounding_status": result.get("grounding_status"),
        "citations": result.get("citations") or [],
        "evaluations": {
            "document_evaluations": doc_evals,
            "document_relevance_score": _serialize_model(result.get("document_relevance_score")),
            "question_relevance_score": _serialize_model(result.get("question_relevance_score")),
        },
        "generation_attempts": int(result.get("generation_attempts") or 0),
        "web_search_attempts": int(result.get("web_search_attempts") or 0),
        "latency_ms": round(latency_ms, 2),
    }


def _format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    llm_provider: str
    gemini_configured: bool
    openai_configured: bool
    tavily_configured: bool
    model: str
    supported_format_count: int
    hybrid_search_enabled: bool = HYBRID_SEARCH_ENABLED
    reranker_provider: str = RERANKER_PROVIDER


class FormatsResponse(BaseModel):
    count: int
    extensions: List[str]


class IngestResponse(BaseModel):
    filename: str
    content_hash: str
    chunks_added: int
    skipped_duplicate: bool
    total_chunks_in_store: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def strip_and_reject_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class EvaluationSummary(BaseModel):
    document_evaluations: List[Dict[str, Any]] = Field(default_factory=list)
    document_relevance_score: Optional[Dict[str, Any]] = None
    question_relevance_score: Optional[Dict[str, Any]] = None


class QueryResponse(BaseModel):
    answer: str
    search_method: str
    retrieval_mode: Optional[str] = None
    grounding_status: Optional[str] = None
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    evaluations: EvaluationSummary
    generation_attempts: int
    web_search_attempts: int
    latency_ms: float


class DeleteIndexResponse(BaseModel):
    status: str
    indexed_chunks: int


def create_app(
    ingestion_service: Optional[IngestionService] = None,
    pipeline_factory: Optional[Callable[[], Any]] = None,
) -> FastAPI:
    """Create the FastAPI app with optional dependency injection for tests."""
    service = ingestion_service or IngestionService()

    def get_pipeline() -> Any:
        if pipeline_factory is not None:
            return pipeline_factory()
        retriever = None
        if service.count_chunks() > 0:
            retriever = service.get_retriever()
        return RAGPipeline(retriever=retriever)

    app = FastAPI(
        title="ResearchMind-AI API",
        version="1.0.0",
        description=(
            "Agentic RAG backend powered by LangGraph, ChromaDB, and FastAPI "
            "with bounded self-correction, Tavily web fallback, and SSE streaming."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    max_upload_bytes = MAX_UPLOAD_MB * 1024 * 1024

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=307)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        provider = get_active_provider_or_none()
        return HealthResponse(
            status="ok",
            indexed_chunks=service.count_chunks(),
            llm_provider=provider or "unconfigured",
            gemini_configured=bool(get_google_api_key()),
            openai_configured=bool(os.getenv("OPENAI_API_KEY")),
            tavily_configured=bool(os.getenv("TAVILY_API_KEY")),
            model=get_active_model_name(provider),
            supported_format_count=len(SUPPORTED_EXTENSIONS),
            hybrid_search_enabled=HYBRID_SEARCH_ENABLED,
            reranker_provider=RERANKER_PROVIDER,
        )

    @app.get("/formats", response_model=FormatsResponse)
    def formats() -> FormatsResponse:
        sorted_exts = sorted(SUPPORTED_EXTENSIONS)
        return FormatsResponse(count=len(sorted_exts), extensions=sorted_exts)

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(file: UploadFile = File(...)) -> IngestResponse:
        safe_name = sanitize_filename(file.filename or "")
        if not service.loader.is_supported_format(safe_name):
            ext = service.loader.get_file_extension(safe_name) or "unknown"
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '.{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            )

        # Read up to max_upload_bytes + 1 to enforce size limit without buffering huge payloads.
        raw_bytes = await file.read(max_upload_bytes + 1)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
            )

        try:
            result = service.ingest_bytes(
                content=raw_bytes,
                filename=safe_name,
                mime_type=file.content_type or "application/octet-stream",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Document ingestion failed for %s", safe_name)
            raise HTTPException(status_code=500, detail="Failed to ingest document.") from exc

        return IngestResponse(
            filename=result.filename,
            content_hash=result.content_hash,
            chunks_added=result.chunks_added,
            skipped_duplicate=result.skipped_duplicate,
            total_chunks_in_store=result.total_chunks_in_store,
        )

    @app.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        start = time.perf_counter()
        try:
            pipeline = get_pipeline()
            result = pipeline.process_question(payload.question)
        except Exception as exc:
            logger.exception("RAG query failed")
            raise HTTPException(status_code=500, detail="Failed to process query.") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        return QueryResponse(**_build_query_payload(result, latency_ms))

    @app.post("/query/stream")
    def query_stream(payload: QueryRequest) -> StreamingResponse:
        def event_generator() -> Iterator[str]:
            start = time.perf_counter()
            try:
                pipeline = get_pipeline()
                for event in pipeline.stream_question(payload.question):
                    event_type = event.get("event")
                    if event_type == "node":
                        yield _format_sse(
                            "node",
                            {
                                "node": event.get("node"),
                                "search_method": event.get("search_method"),
                                "retrieval_mode": event.get("retrieval_mode"),
                                "grounding_status": event.get("grounding_status"),
                                "generation_attempts": event.get("generation_attempts", 0),
                                "web_search_attempts": event.get("web_search_attempts", 0),
                            },
                        )
                    elif event_type == "final":
                        latency_ms = (time.perf_counter() - start) * 1000.0
                        yield _format_sse(
                            "final",
                            _build_query_payload(event.get("result") or {}, latency_ms),
                        )
            except Exception:
                logger.exception("Streaming RAG query failed")
                yield _format_sse("error", {"error": "Streaming query execution failed."})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.delete("/index", response_model=DeleteIndexResponse)
    def delete_index() -> DeleteIndexResponse:
        service.clear()
        return DeleteIndexResponse(status="cleared", indexed_chunks=0)

    return app


app = create_app()
