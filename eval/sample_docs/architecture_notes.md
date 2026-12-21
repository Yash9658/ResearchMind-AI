# ResearchMind-AI Architecture Notes

## 1. System Overview
ResearchMind-AI is a modular Retrieval-Augmented Generation (RAG) system built with LangGraph, LangChain, ChromaDB, FastAPI, and Streamlit. It supports question answering over user-uploaded documents with automated relevance grading, hallucination verification, and conditional web search fallback via Tavily.

The system exposes two interfaces over the same framework-agnostic core:
- A FastAPI HTTP service (`api.py`) running on port 8000 with JSON and Server-Sent Events (SSE) streaming endpoints.
- A Streamlit web interface (`app.py`) for interactive document upload, evaluation tables, and debugging.

## 2. Document Ingestion and Supported Formats
The loader (`multimodal_loader.py`) accepts exactly 15 file extensions grouped into three categories:
- Documents: `.pdf`, `.docx`, `.doc`, `.txt`, `.md`
- Data and Config: `.xlsx`, `.xls`, `.csv`, `.json`, `.yaml`, `.yml`
- Source Code: `.py`, `.js`, `.html`, `.xml`

Spreadsheets in `.xlsx` format are parsed with `openpyxl` so the API container does not require PyTorch or OCR packages. Legacy `.xls` files require optional `unstructured` dependencies.

Before parsing uploaded bytes, filenames are cleaned with `sanitize_filename()` to strip directory traversal segments and unsafe characters. Raw uploads are capped at `MAX_UPLOAD_MB` (default 15 MB).

## 3. Deduplication, Chunking, and Vector Storage
Each uploaded file is hashed using SHA-256 (`compute_sha256()`). Before re-parsing or calling OpenAI embeddings, `IngestionService.ingest_bytes()` queries ChromaDB for the `content_hash` metadata field. If a match already exists, ingestion skips re-embedding and returns `skipped_duplicate: true` with `chunks_added: 0`.

New documents are split with `RecursiveCharacterTextSplitter.from_tiktoken_encoder` using default `CHUNK_SIZE=1000` tokens and `CHUNK_OVERLAP=100` tokens. Using `split_documents()` preserves per-document metadata (such as page number, sheet name, original filename, and content hash) and attaches `chunk_id`, `total_chunks`, and `chunk_size`.

Embeddings default to `text-embedding-3-small` and are stored persistently in ChromaDB collection `rag-chroma` under `CHROMA_PERSIST_DIR` (default `./.chroma`, mounted at `/app/.chroma` in Docker Compose).

## 4. LangGraph Workflow and Guardrails
The agentic pipeline (`RAGPipeline` in `rag_workflow.py`) executes five LangGraph nodes:
1. `retrieve`: Fetches the top `RETRIEVAL_TOP_K` (default 4) chunks from ChromaDB.
2. `grade_documents`: Grades each retrieved chunk with Pydantic structured outputs (`EvaluateDocs`). Irrelevant chunks are dropped and trigger online search fallback.
3. `search_online`: Queries Tavily (up to `TAVILY_SEARCH_RESULTS=3` results) when `TAVILY_API_KEY` is configured. Missing keys or API failures log a warning and return an empty list instead of crashing.
4. `generate_answer`: Synthesizes an answer from filtered document and/or web context using `gpt-4o-mini` at `LLM_TEMPERATURE=0`. If context is empty, it returns an explicit abstention message with `grounding_status: "insufficient_context"`.
5. `verify_answer`: A dedicated LangGraph node (not a conditional edge) that grades answer grounding (`DocumentRelevance`) and question coverage (`QuestionRelevance`) so scores are persisted inside `GraphState`.

To prevent infinite loops and runaway token spend, retries are strictly bounded:
- `MAX_GENERATION_RETRIES` defaults to 2, allowing 1 initial attempt plus 2 retries (3 total generations maximum). If still ungrounded after the cap, the workflow terminates with `grounding_status: "ungrounded_max_retries"`.
- `MAX_WEB_SEARCHES` defaults to 1 per question.

All four LLM chains in `chains/` use a lazy `@lru_cache` factory (`get_chat_llm()` in `chains/llm.py`) so importing modules or running unit tests never requires `OPENAI_API_KEY`.

## 5. FastAPI Endpoints and Streaming
The API exposes six endpoints:
- `GET /health`: Reports service status, indexed chunk count, API key readiness flags, configured model, and supported format count.
- `GET /formats`: Returns the sorted list of 15 supported extensions.
- `POST /ingest`: Accepts multipart file upload, validates extension (`400`), rejects empty files (`400`), enforces `MAX_UPLOAD_MB` (`413`), and returns deduplication metadata.
- `POST /query`: Runs the full LangGraph pipeline and returns `answer`, `search_method`, `grounding_status`, deduplicated `citations`, serialized `evaluations`, attempt counters, and `latency_ms`.
- `POST /query/stream`: Streams `text/event-stream` SSE events emitting `event: node` progress updates as each LangGraph node completes, followed by `event: final` with the complete response payload (or `event: error` on failure).
- `DELETE /index`: Deletes the active ChromaDB collection and empties the persistence directory contents while keeping Docker named-volume mount points intact.

## 6. Deployment, Observability, and CI
The FastAPI service is packaged in a `python:3.12-slim` Docker image running as a non-root user (`appuser`) with a built-in Python HTTP healthcheck targeting `http://127.0.0.1:8000/health`. `docker-compose.yml` mounts the persistent `chroma_data` volume at `/app/.chroma` and sets `ANONYMIZED_TELEMETRY=False`.

Optional LangSmith tracing is controlled via `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT` (default `ResearchMind-AI`).

GitHub Actions CI (`.github/workflows/ci.yml`) runs on Python 3.12 without requiring external API keys: it installs `requirements.txt` and `requirements-dev.txt`, byte-compiles all modules, executes the Pytest suite, and builds both the FastAPI and Streamlit Docker targets.
