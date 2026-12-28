"""Streamlit-free ingestion service with SHA-256 deduplication and persistent ChromaDB."""
import logging
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    HYBRID_BM25_WEIGHT,
    HYBRID_CANDIDATE_K,
    HYBRID_SEARCH_ENABLED,
    HYBRID_VECTOR_WEIGHT,
    RERANKER_MODEL,
    RERANKER_PROVIDER,
    RETRIEVAL_TOP_K,
    RRF_K,
)
from src.hybrid_retriever import HybridRetriever
from src.multimodal_loader import MultiFormatDocumentLoader, compute_sha256, sanitize_filename

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    filename: str
    content_hash: str
    chunks_added: int
    skipped_duplicate: bool
    total_chunks_in_store: int


def default_text_splitter(documents: List[Any], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Split documents while preserving each source document's original metadata."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    splits = splitter.split_documents(documents)
    total = len(splits)
    for idx, split in enumerate(splits):
        split.metadata.update(
            {
                "chunk_id": idx,
                "total_chunks": total,
                "chunk_size": len(split.page_content),
            }
        )
    return splits


class IngestionService:
    """Framework-agnostic document ingestion pipeline backed by ChromaDB."""

    def __init__(
        self,
        loader: Optional[MultiFormatDocumentLoader] = None,
        collection_name: str = CHROMA_COLLECTION_NAME,
        persist_dir: str = CHROMA_PERSIST_DIR,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        top_k: int = RETRIEVAL_TOP_K,
        embedding_function: Any = None,
        vector_store: Any = None,
        splitter_fn: Callable[..., List[Any]] = default_text_splitter,
    ):
        self.loader = loader or MultiFormatDocumentLoader()
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self._embedding_function = embedding_function
        self._vector_store = vector_store
        self._splitter_fn = splitter_fn

    def _get_embeddings(self):
        if self._embedding_function is None:
            from src.chains.llm import get_embeddings

            self._embedding_function = get_embeddings()
        return self._embedding_function

    def get_vector_store(self):
        if self._vector_store is None:
            from langchain_chroma import Chroma

            self._vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self._get_embeddings(),
                persist_directory=self.persist_dir,
            )
        return self._vector_store

    def get_dense_retriever(self, k: Optional[int] = None):
        store = self.get_vector_store()
        return store.as_retriever(search_kwargs={"k": k or self.top_k})

    def list_documents(self) -> List[Any]:
        """Return all indexed chunks from the vector store for BM25 hybrid indexing."""
        if self._vector_store is None and not os.path.exists(self.persist_dir):
            return []
        try:
            store = self.get_vector_store()
            payload = store.get(include=["documents", "metadatas"]) or {}
            texts = payload.get("documents") or []
            metadatas = payload.get("metadatas") or [{} for _ in texts]
            try:
                from langchain_core.documents import Document

                return [
                    Document(page_content=text, metadata=dict(meta or {}))
                    for text, meta in zip(texts, metadatas)
                    if text is not None
                ]
            except ImportError:
                from types import SimpleNamespace

                return [
                    SimpleNamespace(page_content=text, metadata=dict(meta or {}))
                    for text, meta in zip(texts, metadatas)
                    if text is not None
                ]
        except Exception as exc:
            logger.warning("Unable to load indexed documents for BM25: %s", exc)
            return []

    def get_retriever(self, k: Optional[int] = None, hybrid: Optional[bool] = None):
        top_k = k or self.top_k
        use_hybrid = HYBRID_SEARCH_ENABLED if hybrid is None else bool(hybrid)
        if not use_hybrid:
            return self.get_dense_retriever(k=top_k)

        candidate_k = max(HYBRID_CANDIDATE_K, top_k)
        dense_retriever = self.get_dense_retriever(k=candidate_k)
        return HybridRetriever(
            dense_retriever=dense_retriever,
            documents_provider=self.list_documents,
            top_k=top_k,
            candidate_k=candidate_k,
            vector_weight=HYBRID_VECTOR_WEIGHT,
            bm25_weight=HYBRID_BM25_WEIGHT,
            rrf_k=RRF_K,
            reranker_provider=RERANKER_PROVIDER,
            reranker_model=RERANKER_MODEL,
        )

    def count_chunks(self) -> int:
        if self._vector_store is None and not os.path.exists(self.persist_dir):
            return 0
        try:
            store = self.get_vector_store()
            result = store.get(include=[])
            return len(result.get("ids", []))
        except Exception as exc:
            logger.warning("Unable to count indexed chunks: %s", exc)
            return 0

    def has_content_hash(self, content_hash: str) -> bool:
        if self._vector_store is None and not os.path.exists(self.persist_dir):
            return False
        try:
            store = self.get_vector_store()
            existing = store.get(where={"content_hash": content_hash}, limit=1, include=[])
            return len(existing.get("ids", [])) > 0
        except Exception as exc:
            logger.warning("Hash deduplication lookup failed: %s", exc)
            return False

    def ingest_bytes(
        self,
        content: bytes,
        filename: str,
        mime_type: str = "application/octet-stream",
    ) -> IngestionResult:
        safe_name = sanitize_filename(filename)
        content_hash = compute_sha256(content)

        # Validate extension before touching the vector store.
        if not self.loader.is_supported_format(safe_name):
            ext = self.loader.get_file_extension(safe_name)
            raise ValueError(f"Unsupported file type: .{ext or 'unknown'}")

        if self.has_content_hash(content_hash):
            logger.info("Skipping duplicate document %s (sha256=%s...)", safe_name, content_hash[:12])
            return IngestionResult(
                filename=safe_name,
                content_hash=content_hash,
                chunks_added=0,
                skipped_duplicate=True,
                total_chunks_in_store=self.count_chunks(),
            )

        documents = self.loader.load_bytes(content, safe_name, mime_type=mime_type)
        chunks = self._splitter_fn(documents, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        for chunk in chunks:
            chunk.metadata["content_hash"] = content_hash

        if chunks:
            store = self.get_vector_store()
            store.add_documents(chunks)

        return IngestionResult(
            filename=safe_name,
            content_hash=content_hash,
            chunks_added=len(chunks),
            skipped_duplicate=False,
            total_chunks_in_store=self.count_chunks(),
        )

    def ingest_file_path(self, file_path: str) -> IngestionResult:
        with open(file_path, "rb") as handle:
            content = handle.read()
        return self.ingest_bytes(content, os.path.basename(file_path))

    def clear(self) -> None:
        if self._vector_store is not None and hasattr(self._vector_store, "delete_collection"):
            try:
                self._vector_store.delete_collection()
            except Exception as exc:
                logger.warning("Failed to delete Chroma collection cleanly: %s", exc)
        self._vector_store = None
        # Release ChromaDB's cached SQLite handles before deleting files on disk;
        # otherwise subsequent ingest calls in the same process hit stale descriptors.
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        if os.path.isdir(self.persist_dir):
            # Remove contents rather than the directory itself so Docker named-volume mount points stay intact.
            for entry in os.listdir(self.persist_dir):
                target = os.path.join(self.persist_dir, entry)
                if os.path.isdir(target) and not os.path.islink(target):
                    shutil.rmtree(target)
                else:
                    os.unlink(target)
        elif os.path.exists(self.persist_dir):
            os.unlink(self.persist_dir)


class DocumentProcessor:
    """Backwards-compatible Streamlit wrapper delegating to IngestionService."""

    def __init__(self, document_loader):
        self.document_loader = document_loader
        self.service = IngestionService(loader=document_loader.base_loader)

    def process_file(self, user_file):
        import streamlit as st
        from src.ui_components import render_file_analysis
        from src.utils import get_file_key

        if user_file is None:
            return None

        current_file_key = get_file_key(user_file)
        if st.session_state.get("processed_file") == current_file_key and st.session_state.get("retriever"):
            return st.session_state.get("retriever")

        try:
            file_info = self.document_loader.get_upload_info(user_file)
            render_file_analysis(file_info)

            if not file_info["is_supported"]:
                st.error(f"❌ Unsupported file type: .{file_info['extension']}")
                st.info(f"📋 Supported formats: {self.document_loader.get_supported_extensions_display()}")
                return None

            progress_bar = st.progress(0)
            status_text = st.empty()
            status_text.text("🔄 Parsing, deduplicating, and indexing document...")
            progress_bar.progress(50)

            result = self.service.ingest_bytes(
                content=user_file.getvalue(),
                filename=user_file.name,
                mime_type=getattr(user_file, "type", "application/octet-stream"),
            )

            progress_bar.progress(100)
            if result.skipped_duplicate:
                st.info(f"♻️ `{result.filename}` is already indexed (SHA-256 match) — skipped re-embedding.")
            else:
                st.success(f"✅ Indexed {result.chunks_added} chunk(s) from {result.filename}.")

            time.sleep(0.3)
            progress_bar.empty()
            status_text.empty()

            retriever = self.service.get_retriever()
            st.session_state.processed_file = current_file_key
            st.session_state.retriever = retriever
            return retriever
        except Exception as exc:
            st.error(f"❌ Error processing file: {exc}")
            st.info("💡 Please verify the file format and API keys, then try again.")
            return None
