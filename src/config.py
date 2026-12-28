"""Configuration settings for ResearchMind-AI (Streamlit UI & FastAPI service)."""
import os
from dotenv import load_dotenv

load_dotenv()

# UI Configuration
PAGE_TITLE = "ResearchMind-AI"
PAGE_ICON = "🔎"
LAYOUT = "wide"
SIDEBAR_STATE = "expanded"

# File Processing Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag-chroma")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./.chroma")

# Model & Workflow Configuration (supports Google Gemini free tier & OpenAI)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "4"))
HYBRID_SEARCH_ENABLED = os.getenv("HYBRID_SEARCH_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
HYBRID_VECTOR_WEIGHT = float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.7"))
HYBRID_BM25_WEIGHT = float(os.getenv("HYBRID_BM25_WEIGHT", "0.3"))
HYBRID_CANDIDATE_K = int(os.getenv("HYBRID_CANDIDATE_K", "12"))
RRF_K = int(os.getenv("RRF_K", "60"))
RERANKER_PROVIDER = os.getenv("RERANKER_PROVIDER", "auto").strip().lower()
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "").strip()
TAVILY_SEARCH_RESULTS = int(os.getenv("TAVILY_SEARCH_RESULTS", "3"))
MAX_GENERATION_RETRIES = int(os.getenv("MAX_GENERATION_RETRIES", "2"))
MAX_WEB_SEARCHES = int(os.getenv("MAX_WEB_SEARCHES", "1"))

# API Configuration
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://localhost:3000,http://localhost:5173").split(",")
    if origin.strip()
]

# Supported File Types (15 formats)
SUPPORTED_EXTENSIONS = [
    "pdf", "docx", "doc", "csv", "xlsx", "xls",
    "txt", "md", "json", "yaml", "yml",
    "py", "js", "html", "xml",
]

# UI Messages
UPLOAD_PLACEHOLDER_TITLE = "📤 Upload a document to get started"
UPLOAD_PLACEHOLDER_TEXT = "Once you upload a file, you'll be able to ask questions about its content."
QUESTION_PLACEHOLDER = "What is the main topic of this document?"

# File Categories for UI Display
FILE_CATEGORIES = {
    "📄 Documents": ["PDF (.pdf)", "Word (.docx, .doc)", "Text (.txt, .md)"],
    "📊 Data & Config": ["Excel (.xlsx, .xls)", "CSV (.csv)", "JSON (.json)", "YAML (.yaml, .yml)"],
    "💻 Code Files": ["Python (.py)", "JavaScript (.js)", "HTML (.html)", "XML (.xml)"],
}
