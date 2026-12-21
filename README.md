# ResearchMind-AI

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.60-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.13-blue.svg)](https://python.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.23-purple.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41.1-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Agentic Retrieval-Augmented Generation (RAG) platform powered by **LangGraph**, **ChromaDB**, **FastAPI** (with Server-Sent Events streaming), and an interactive **Streamlit** dashboard.

Upload documents across **15 file formats**, query them through a self-correcting LangGraph state machine with **bounded retries** and **Tavily web fallback**, and inspect grounded citations and Pydantic evaluation outputs on every response.

**Live Links:**
- **API Docs (Swagger UI, Render):** https://researchmind-ai-api.onrender.com/docs *(bare `/` redirects to `/docs`)*
- **Interactive UI (Streamlit):** run locally at `http://localhost:8501` via Docker Compose, or deploy `app.py` to Streamlit Community Cloud using `requirements-ui.txt`.

---

## Architecture

A framework-agnostic core (`RAGPipeline` + `IngestionService`) serves both the FastAPI HTTP/SSE service and the Streamlit UI without UI coupling.

```mermaid
flowchart LR
    Client["Client (curl / UI / Frontend)"] --> API["FastAPI Service (api.py)"]
    User["Interactive User"] --> UI["Streamlit UI (app.py)"]

    API --> Ingest["IngestionService\n(SHA-256 dedup + tiktoken split)"]
    UI --> Ingest
    Ingest --> Chroma[("ChromaDB\nPersistent Store")]

    API --> Graph["RAGPipeline\n(LangGraph StateGraph)"]
    UI --> Graph

    subgraph LangGraph["Bounded Agentic Workflow"]
        direction LR
        R["retrieve"] --> G["grade_documents"]
        G -->|relevant| Gen["generate_answer"]
        G -->|"missing/irrelevant\n(web < MAX_WEB_SEARCHES)"| Web["search_online\n(Tavily fallback)"]
        Web --> Gen
        Gen --> V["verify_answer\n(persists eval scores)"]
        V -->|"ungrounded\n(attempts <= MAX_GENERATION_RETRIES)"| Gen
        V -->|"not addressed\n(web < MAX_WEB_SEARCHES)"| Web
        V -->|"grounded / cap hit"| End(["END + Citations"])
    end

    Graph --> R
    R <--> Chroma
    Web -.-> Tavily["Tavily Search API"]
    Graph -.-> LS["LangSmith Tracing (optional)"]
```

![Workflow Graph](screenshots/graph.png)

---

## Key Engineering Highlights

- **Decoupled core (`rag_workflow.py`, `document_processor.py`):** `RAGPipeline` and `IngestionService` have zero Streamlit dependency, allowing reuse across FastAPI, Streamlit, the evaluation CLI, and Pytest with injected fakes.
- **Bounded self-correction:** Enforces `MAX_GENERATION_RETRIES` (default `2`, i.e. 1 initial draft + 2 retries max) and `MAX_WEB_SEARCHES` (default `1`), eliminating infinite hallucination and web-search loops.
- **Dedicated `verify_answer` node:** Grounding (`DocumentRelevance`) and question-coverage (`QuestionRelevance`) evaluations return directly from a LangGraph node rather than mutating state inside a conditional edge, ensuring scores persist in `GraphState`.
- **Lazy LLM initialization (`chains/llm.py`):** All chains use a `@lru_cache` factory (`get_chat_llm()`), so modules and CI tests import and run cleanly without `OPENAI_API_KEY`.
- **Content-addressed ingestion:** Computes SHA-256 digests (`compute_sha256()`) to skip re-embedding duplicate uploads across restarts, sanitizes upload filenames (`sanitize_filename()`) against path traversal, enforces `MAX_UPLOAD_MB`, and preserves per-document metadata using `split_documents()`.
- **Lean Excel & container support:** Parses `.xlsx` via `openpyxl` instead of bundling PyTorch/OCR (`unstructured[local-inference]`). Runs inside a non-root `python:3.12-slim` image with Docker volume persistence.
- **Safe web fallback:** Missing `TAVILY_API_KEY` or Tavily errors log a warning and degrade gracefully instead of crashing queries.

---

## Supported File Formats (15)

| Category | Extensions |
|---|---|
| Documents | `.pdf`, `.docx`, `.doc`, `.txt`, `.md` |
| Data & Config | `.xlsx` (`openpyxl`), `.xls` (optional `unstructured`), `.csv`, `.json`, `.yaml`, `.yml` |
| Source Code | `.py`, `.js`, `.html`, `.xml` |

---

## FastAPI Endpoints

Run the API locally or with Docker Compose on `http://localhost:8000` (interactive OpenAPI docs at `/docs`).

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service status, indexed chunk count, key readiness flags, model, supported format count |
| `GET` | `/formats` | Sorted list of all 15 supported extensions |
| `POST` | `/ingest` | Multipart upload (`file`), extension check (`400`), empty-file check (`400`), size limit (`413`), SHA-256 dedup |
| `POST` | `/query` | Runs the full LangGraph pipeline; returns `answer`, `search_method`, `grounding_status`, `citations`, `evaluations`, attempt counters, and `latency_ms` |
| `POST` | `/query/stream` | Server-Sent Events (`text/event-stream`) emitting `event: node` progress updates followed by `event: final` (or `event: error`) |
| `DELETE` | `/index` | Deletes the ChromaDB collection and empties persistence directory contents (safe with Docker volume mounts) |

### Quick `curl` Examples

```bash
# 1. Check health
curl http://localhost:8000/health

# 2. Ingest a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@eval/sample_docs/architecture_notes.md"

# 3. Stream LangGraph node transitions via SSE
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How does ResearchMind-AI prevent infinite retry loops?"}'
```

---

## Quick Start

### Option A: Docker Compose (FastAPI API + Streamlit UI)

```bash
cp .env.example .env
# Add OPENAI_API_KEY (and optionally TAVILY_API_KEY / LANGCHAIN_API_KEY) to .env

docker compose up --build
```

Both interfaces start together with separate persistent ChromaDB volumes (`chroma_data` and `chroma_data_ui`):
- **Streamlit UI (drag-and-drop website):** http://localhost:8501
- **FastAPI Docs (Swagger UI):** http://localhost:8000/docs

### Option B: Local Python 3.12 Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# FastAPI + tests (lean install)
pip install -r requirements-api.txt -r requirements-dev.txt
cp .env.example .env

# Run FastAPI server
uvicorn api:app --reload --port 8000
```

To run the **Streamlit dashboard** locally instead (lean install, no PyTorch/OCR):

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

For deployment:
- **FastAPI container (`Dockerfile`):** works on Render / Fly.io / Railway / Hugging Face Spaces (Docker SDK).
- **Streamlit UI (`app.py`):** deploy on Streamlit Community Cloud using **`requirements-ui.txt`** (avoid full `requirements.txt` unless you need legacy `.xls` OCR). Set `CLEAR_CHROMA_ON_START=false` on shared multi-user deployments so new visitors do not clear another user's session index.

---

## Testing & CI

GitHub Actions (`.github/workflows/ci.yml`) runs on Python 3.12 with **zero external API keys required**:

1. Installs `requirements-api.txt` and `requirements-dev.txt`.
2. Byte-compiles every Python module (`py_compile`).
3. Runs the Pytest suite (`tests/`): loader sanitization & openpyxl parsing, SHA-256 ingestion deduplication, LangGraph routing/retry-cap/persistence/streaming, FastAPI endpoints & SSE framing, and evaluation harness scoring/schema checks.
4. Builds the production FastAPI Docker image (`Dockerfile`).

```bash
pytest -v
```

---

## Reproducible Evaluation Harness (`eval/`)

`eval/run_eval.py` compares a single-shot **vanilla RAG** baseline (retrieve + generate only) against the **agentic LangGraph RAG** pipeline over a curated 30-question golden dataset (`eval/golden_dataset.json`) built from `eval/sample_docs/architecture_notes.md`:

- `in_doc_factual` (14) — single-fact lookups
- `multi_section_synthesis` (6) — cross-section questions
- `web_fallback` (5) — out-of-scope factual queries expecting Tavily fallback
- `unanswerable_trap` (5) — nonexistent system details testing honest abstention

Metrics reported: **mean keyword recall**, **expected route accuracy**, **grounding pass rate**, **trap abstention rate**, and **p50/p95 latency (ms)**.

No synthetic or unverified scores are checked into this repo. To generate live benchmark numbers with your own key:

```bash
export OPENAI_API_KEY=...
export TAVILY_API_KEY=...   # optional, enables web_fallback questions
python eval/run_eval.py
```

Results are written locally to `eval/results.json` (gitignored) and printed as a Markdown table.

---

## Streamlit UI Screenshots

| Document Upload | Q&A Interface |
|---|---|
| ![Document Upload Interface](screenshots/document-upload.png) | ![Q&A Interface](screenshots/qa-interface.png) |

| Evaluation Details | LangSmith Tracing (Optional) |
|---|---|
| ![Evaluation Results](screenshots/evaluations.png) | ![LangSmith Tracing](screenshots/langsmith-tracing.png) |

---

## Repository Structure

```text
ResearchMind-AI/
├── api.py                     # FastAPI service with JSON & SSE streaming endpoints
├── app.py                     # Streamlit interactive UI
├── config.py                  # Env-configurable settings & guardrails
├── state.py                   # LangGraph GraphState TypedDict
├── rag_workflow.py            # Streamlit-free bounded RAGPipeline + RAGWorkflow wrapper
├── document_processor.py      # IngestionService (SHA-256 dedup, ChromaDB) + wrapper
├── multimodal_loader.py       # 15-format loader, openpyxl .xlsx reader, sanitization
├── document_loader.py         # Streamlit upload adapter delegating to load_bytes()
├── ui_components.py           # Streamlit layout helpers
├── utils.py                   # File-key hashing & session helpers
├── chains/
│   ├── llm.py                 # Lazy @lru_cache ChatOpenAI factory
│   ├── evaluate.py            # Chunk relevance grader (EvaluateDocs)
│   ├── generate_answer.py     # Grounded answer synthesis chain
│   ├── document_relevance.py  # Hallucination / grounding grader (DocumentRelevance)
│   └── question_relevance.py  # Question-coverage grader (QuestionRelevance)
├── eval/
│   ├── sample_docs/
│   │   └── architecture_notes.md
│   ├── golden_dataset.json    # 30 curated evaluation questions
│   └── run_eval.py            # Vanilla vs. agentic benchmark runner
├── tests/                     # Pytest suite (loader, ingestion, workflow, API, eval)
├── Dockerfile                 # python:3.12-slim non-root FastAPI image
├── Dockerfile.ui              # python:3.12-slim non-root Streamlit UI image
├── docker-compose.yml         # API (:8000) + UI (:8501) with separate Chroma volumes
├── requirements-api.txt       # Lean API/CI/Docker dependencies
├── requirements-ui.txt        # Lean Streamlit Cloud / UI Docker dependencies
├── requirements-dev.txt       # pytest + httpx
├── requirements.txt           # Full legacy deps incl. optional unstructured[local-inference]
└── .github/workflows/ci.yml   # Python 3.12 syntax check, Pytest, API + UI Docker builds
```

---

## License

MIT — see [LICENSE](LICENSE).
