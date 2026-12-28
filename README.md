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
- **Live App (Streamlit UI):** https://researchmind-ai-brzqtvyldtfvmysl7rctn3.streamlit.app/
- **API Docs (Swagger UI, Render):** https://researchmind-ai-api.onrender.com/docs *(bare `/` redirects to `/docs`)*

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

- **Decoupled core (`rag_workflow.py`, `document_processor.py`, `hybrid_retriever.py`):** `RAGPipeline`, `IngestionService`, and `HybridRetriever` have zero Streamlit dependency, allowing reuse across FastAPI, Streamlit, the evaluation CLI, and Pytest with injected fakes.
- **Lean hybrid retrieval (zero-PyTorch default):** Combines ChromaDB dense vector search with a pure-Python Okapi BM25 index (`BM25Index`, preserving technical IDs like `SHA-256` and `gpt-4o-mini`) fused via weighted Reciprocal Rank Fusion (`HYBRID_VECTOR_WEIGHT=0.7`, `HYBRID_BM25_WEIGHT=0.3`, `RRF_K=60`). Optionally activates `flashrank` (ONNX) or `sentence-transformers` (`CrossEncoder`) reranking when installed (`RERANKER_PROVIDER=auto|rrf|flashrank|cross_encoder|none`).
- **Precision-first web fallback routing:** `grade_documents` drops irrelevant chunks without eagerly triggering Tavily just because one chunk missed; web search fires immediately only when *zero* relevant chunks remain, or later from `verify_answer` when the retained documents fail to answer the question (`hybrid` route).
- **Bounded self-correction:** Enforces `MAX_GENERATION_RETRIES` (default `2`, i.e. 1 initial draft + 2 retries max) and `MAX_WEB_SEARCHES` (default `1`), eliminating infinite hallucination and web-search loops.
- **Dedicated `verify_answer` node:** Grounding (`DocumentRelevance`) and question-coverage (`QuestionRelevance`) evaluations return directly from a LangGraph node rather than mutating state inside a conditional edge, ensuring scores persist in `GraphState`.
- **Multi-provider free-tier LLM factory (`src/chains/llm.py`):** Supports **Google Gemini free tier** (`gemini-3.5-flash-lite` + `models/gemini-embedding-001`, no card required) and **OpenAI** (`gpt-4o-mini` + `text-embedding-3-small`) via `LLM_PROVIDER=auto|gemini|openai`, with lazy `@lru_cache` init so modules and CI tests run without any API key.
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
# Add a FREE GOOGLE_API_KEY (from https://aistudio.google.com/apikey)
# OR an OPENAI_API_KEY (plus optional TAVILY_API_KEY) to .env

docker compose up --build
```

Both interfaces start together with separate persistent ChromaDB volumes (`chroma_data` and `chroma_data_ui`):
- **Streamlit UI (drag-and-drop website):** http://localhost:8501
- **FastAPI Docs (Swagger UI):** http://localhost:8000/docs

### Option B: Local Python 3.12 Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# FastAPI + Streamlit + tests (single lean install)
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env

# Run FastAPI server (:8000) or Streamlit visual UI (:8501)
uvicorn api:app --reload --port 8000
streamlit run app.py
```

For deployment:
- **FastAPI container (`Dockerfile`, default `api` stage):** works on Render / Fly.io / Railway / Hugging Face Spaces (Docker SDK).
- **Streamlit UI (`app.py`):** deploy directly on Streamlit Community Cloud — it installs root `requirements.txt` automatically (no heavy PyTorch/OCR bloat). Set `CLEAR_CHROMA_ON_START=false` in Streamlit Secrets on shared multi-user deployments so new visitors do not clear another user's session index.

---

## Testing & CI

GitHub Actions (`.github/workflows/ci.yml`) runs on Python 3.12 with **zero external API keys required**:

1. Installs `requirements.txt` and `requirements-dev.txt`.
2. Byte-compiles every Python module (`py_compile`).
3. Runs the Pytest suite (`tests/`): loader sanitization & openpyxl parsing, SHA-256 ingestion deduplication, LangGraph routing/retry-cap/persistence/streaming, FastAPI endpoints & SSE framing, and evaluation harness scoring/schema checks.
4. Builds both Docker targets (`--target api` and `--target ui`) from the single `Dockerfile`.

```bash
pytest -v
```

---

## Reproducible Evaluation Harness (`eval/`)

`eval/run_eval.py` runs a 3-way ablation comparing **Dense Vanilla RAG** vs. **Hybrid RRF Vanilla RAG** vs. **Agentic Hybrid LangGraph RAG** over a curated 30-question golden dataset (`eval/golden_dataset.json`) built from `eval/sample_docs/architecture_notes.md`:

- `in_doc_factual` (14) — single-fact lookups
- `multi_section_synthesis` (6) — cross-section questions
- `web_fallback` (5) — out-of-scope factual queries expecting Tavily fallback
- `unanswerable_trap` (5) — nonexistent system details testing honest abstention

Metrics reported: **mean keyword recall**, **expected route accuracy**, **grounding pass rate**, **trap abstention rate**, and **p50/p95 latency (ms)**.

No synthetic or unverified scores are checked into this repo. To generate live benchmark numbers with your own key:

```bash
export GOOGLE_API_KEY=...   # free tier from Google AI Studio (or OPENAI_API_KEY)
export TAVILY_API_KEY=...   # optional, free tier enables web_fallback questions
python eval/run_eval.py --delay 25   # --delay avoids Gemini free-tier 15 RPM limits
```

Results are written locally to `eval/results.json` (gitignored) and printed as a Markdown table.

### Verified Post-Fix Benchmark (`gemini-3.5-flash-lite` + `hybrid_rrf+flashrank`, `30 / 30` questions)

Run on Python 3.12 with `flashrank` (`ms-marco-TinyBERT-L-2-v2`, 3.26 MB ONNX, zero PyTorch), Tavily enabled, and `--delay 25`:

| Metric | Dense Vanilla RAG | Hybrid RRF+FlashRank Vanilla RAG | Agentic Hybrid+FlashRank LangGraph RAG |
| --- | ---: | ---: | ---: |
| Questions evaluated | `30` | `30` | `30` |
| **Mean keyword recall** | `78.00%` | `70.00%` | **`92.67%` (`+14.67 pp` vs. Dense)** |
| **Expected route accuracy** | `80.00%` *(always `"documents"`)* | `80.00%` *(always `"documents"`)* | **`100.00%`** |
| **Grounding pass rate** | N/A *(no verifier)* | N/A *(no verifier)* | **`100.00%`** |
| **Unanswerable trap abstention** | `100.00%` | `100.00%` | **`100.00%`** |
| `p50` latency (ms) | `1,502.1` | `1,697.7` | **`8,886.1`** |
| `p95` latency (ms) | `3,221.6` | `3,158.2` | **`14,589.3`** |

**Before vs. After Fix (Agentic LangGraph Pipeline, `30 / 30` questions):**

| Metric | Pre-Fix Agentic Baseline | Post-Fix Agentic (`hybrid_rrf+flashrank`) | Change |
| --- | ---: | ---: | ---: |
| **Mean keyword recall** | `88.67%` | **`92.67%`** | **`+4.00 pp`** |
| **Expected route accuracy** | `32.00%` | **`100.00%`** | **`+68.00 pp`** |
| **Grounding pass rate** | `90.00%` | **`100.00%`** | **`+10.00 pp`** |
| **Unanswerable trap abstention** | `60.00%` | **`100.00%`** | **`+40.00 pp`** |
| **`p50` latency (ms)** | `10,821.7` | **`8,886.1`** | **`-17.9%`** |
| **`p95` latency (ms)** | `27,848.2` | **`14,589.3`** | **`-47.6%`** |

**Diagnostic Notes (Transparent Scope):**
- **Routing fix confirmed:** Eliminating eager fallback on partial chunk misses moved route accuracy from **`32.00%` → `100.00%`** and cut `p95` latency nearly in half (**`27.8 s` → `14.6 s`**).
- **2-chunk corpus caveat:** `eval/sample_docs/architecture_notes.md` splits into only **2 chunks** while `RETRIEVAL_TOP_K=4`, so both Dense and Hybrid RRF+FlashRank retrieved all 2 chunks (in different order). The `70.00%` vs. `78.00%` Vanilla gap reflects reranked ordering and single-shot LLM variance rather than missing retrieval; benchmarking on a larger multi-document corpus (10+ chunks) is needed to isolate BM25 vs. dense recall gains.
- **Abstention uplift:** Trap abstention reached **`100.00%`** across all three systems due to both the tightened generator prompt and the expanded `ABSTENTION_PHRASES` matcher (`"no mention"`, `"do not mention"`, etc.).

<details>
<summary>Pre-Fix Baseline Benchmark (Historical Reference, <code>gemini-3.5-flash-lite</code>)</summary>

| Metric | Vanilla RAG | Agentic LangGraph RAG |
| --- | ---: | ---: |
| Questions evaluated | `30` | `30` |
| Mean keyword recall | `77.00%` | `88.67%` |
| Grounding pass rate | N/A *(no verifier)* | `90.00%` |
| Unanswerable trap abstention | `20.00%` | `60.00%` |
| Expected route accuracy | `80.00%` *(always `"documents"`)* | `32.00%` |
| `p50` latency (ms) | `1,355.5` | `10,821.7` |
| `p95` latency (ms) | `5,981.0` | `27,848.2` |

</details>

### Multi-Document Retrieval Ablation (`eval/golden_multidoc.json`)

To overcome the 2-chunk ceiling of `architecture_notes.md`, `eval/sample_docs/multidoc/` adds a **10-document PulseGrid engineering corpus** (~3,940 words, **34 chunks** at `--chunk-size 300 --chunk-overlap 40`, so `top_k=4` sees only **11.8%** of the corpus) paired with a 30-question golden set (`eval/golden_multidoc.json`):

- `exact_identifier` (10) — error codes, env vars, Kafka topics, alert names, SDK versions
- `semantic_paraphrase` (8) — paraphrased questions avoiding literal identifiers
- `cross_doc_synthesis` (6) — queries requiring evidence across **2 distinct documents**
- `unanswerable_trap` (6) — plausible questions absent from all 10 documents

Run the **zero-chat-LLM** 3-way retrieval ablation (`Dense Only` vs. `Hybrid BM25+RRF` vs. `Hybrid RRF+FlashRank`, reusing dense candidates per question to cut embedding calls by 67%):

```bash
export GOOGLE_API_KEY=...   # free tier (or OPENAI_API_KEY); no Tavily or chat LLM needed
python eval/run_eval.py \
  --docs-dir eval/sample_docs/multidoc \
  --dataset eval/golden_multidoc.json \
  --chunk-size 300 --chunk-overlap 40 --top-k 4 \
  --retrieval-only \
  --delay 1 \
  --output eval/results_multidoc.json
```

Metrics reported: `Hit@K` (exact chunk), `Source Doc Recall@K`, `All Sources Hit@K`, `Evidence Recall@K`, `MRR@K`, `p50/p95` latency (ms), plus per-category breakdowns.

**Verified Multi-Document Retrieval Ablation (`10` docs, `34` chunks, `top_k=4`, `24` answerable queries):**

| Metric | Dense Only | Hybrid BM25+RRF | Hybrid RRF+FlashRank |
| --- | ---: | ---: | ---: |
| Answerable queries | `24` | `24` | `24` |
| **Hit@4 (exact chunk)** | `95.83%` | **`100.00%` (`+4.17 pp`)** | **`100.00%` (`+4.17 pp`)** |
| **Source Doc Recall@4** | `97.92%` | **`100.00%` (`+2.08 pp`)** | **`100.00%` (`+2.08 pp`)** |
| **All Sources Hit@4** | `95.83%` | **`100.00%` (`+4.17 pp`)** | **`100.00%` (`+4.17 pp`)** |
| **Evidence Recall@4** | `93.75%` | **`100.00%` (`+6.25 pp`)** | **`100.00%` (`+6.25 pp`)** |
| **MRR@4** | `0.9375` | **`0.9479` (`+0.0104`)** | `0.9375` |
| `p50` latency (ms) | `461.6` | `462.1` (`+0.5 ms`) | `520.3` (`+58.7 ms`) |
| `p95` latency (ms) | `548.3` | `548.8` (`+0.5 ms`) | `623.4` (`+75.1 ms`) |

| Category (`Evidence Recall@4` / `MRR@4`) | Dense Only | Hybrid BM25+RRF | Hybrid RRF+FlashRank |
| --- | ---: | ---: | ---: |
| `cross_doc_synthesis` (`6`) | `91.67%` / `1.000` | **`100.00%` / `1.000`** | `100.00%` / `0.917` |
| `exact_identifier` (`10`) | `90.00%` / `0.850` | `100.00%` / `0.875` | **`100.00%` / `0.900`** |
| `semantic_paraphrase` (`8`) | `100.00%` / `1.000` | `100.00%` / `1.000` | `100.00%` / `1.000` |

**Takeaways (Transparent Engineering Scope):**
- **Hybrid BM25+RRF (`+0.5 ms` overhead)** was the best overall trade-off on this 34-chunk corpus: it recovered every Dense miss (`93.75% → 100.00%` Evidence Recall@4, `95.83% → 100.00%` Hit@4 and All Sources Hit@4, `0.9375 → 0.9479` MRR@4) with zero semantic regression.
- **FlashRank ONNX** pushed `exact_identifier` MRR@4 higher (`0.875 → 0.900`) while adding `+58.2 ms` p50 / `+74.6 ms` p95 over RRF and dipping `cross_doc_synthesis` MRR@4 (`1.000 → 0.917`).
- **Scope note:** `34` chunks across `10` distinct documents cleanly separates BM25 vs. dense on exact IDs and cross-doc pairs, though `Dense` already started strong (`93.75%`); larger, noisier corpora (hundreds+ chunks) are where cross-encoder rerankers typically yield larger MRR gains.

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
├── api.py                     # FastAPI backend entrypoint (:8000, / -> /docs redirect)
├── app.py                     # Streamlit visual UI entrypoint (:8501)
├── src/                       # Shared framework-agnostic core package
│   ├── config.py              # Env-configurable settings & guardrails
│   ├── state.py               # LangGraph GraphState TypedDict
│   ├── rag_workflow.py        # Bounded RAGPipeline + Streamlit wrapper
│   ├── hybrid_retriever.py    # Pure-Python BM25 + dense vector RRF + optional reranker
│   ├── document_processor.py  # IngestionService (SHA-256 dedup, ChromaDB) + wrapper
│   ├── multimodal_loader.py   # 15-format loader, openpyxl .xlsx reader, sanitization
│   ├── document_loader.py     # Streamlit upload adapter delegating to load_bytes()
│   ├── ui_components.py       # Streamlit layout helpers & key-status indicator
│   ├── utils.py               # Volume-safe DB reset & SHA-256 file keys
│   └── chains/                # Lazy @lru_cache LLM chains (llm, evaluate, generate, graders)
├── eval/
│   ├── sample_docs/
│   │   ├── architecture_notes.md
│   │   └── multidoc/          # 10-document PulseGrid engineering corpus (34 chunks @ 300/40)
│   ├── golden_dataset.json    # 30 curated single-doc evaluation questions
│   ├── golden_multidoc.json   # 30 multi-doc retrieval/synthesis/trap questions
│   └── run_eval.py            # 3-way ablation runner (--retrieval-only & full end-to-end) with 429 retry/backoff
├── tests/                     # Pytest suite (loader, ingestion, workflow, API, eval)
├── Dockerfile                 # Multi-target python:3.12-slim (ui + api stages)
├── docker-compose.yml         # Runs api (:8000) + ui (:8501) with separate Chroma volumes
├── requirements.txt           # Single lean runtime file (FastAPI, Streamlit, Cloud-safe)
├── requirements-dev.txt       # pytest + httpx
└── .github/workflows/ci.yml   # Python 3.12 syntax check, Pytest, both Docker targets
```

---

## License

MIT — see [LICENSE](LICENSE).
