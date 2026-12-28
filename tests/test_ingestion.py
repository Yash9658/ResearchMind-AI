"""Unit tests for Streamlit-free IngestionService with SHA-256 deduplication."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("dotenv")

from src.document_processor import IngestionService


@dataclass
class FakeDocument:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class FakeVectorStore:
    def __init__(self):
        self.docs: List[FakeDocument] = []
        self.deleted_collection = False

    def add_documents(self, docs: List[FakeDocument]) -> None:
        self.docs.extend(docs)

    def get(self, where=None, limit=None, include=None):
        matches = []
        matched_docs = []
        for idx, doc in enumerate(self.docs):
            if where:
                if all(doc.metadata.get(k) == v for k, v in where.items()):
                    matches.append(str(idx))
                    matched_docs.append(doc)
            else:
                matches.append(str(idx))
                matched_docs.append(doc)
        if limit is not None:
            matches = matches[:limit]
            matched_docs = matched_docs[:limit]
        result = {"ids": matches}
        if include and "documents" in include:
            result["documents"] = [d.page_content for d in matched_docs]
        if include and "metadatas" in include:
            result["metadatas"] = [dict(d.metadata) for d in matched_docs]
        return result

    def as_retriever(self, search_kwargs=None):
        k = (search_kwargs or {}).get("k", 4)
        store = self

        class _Dense:
            def invoke(self, query):
                return store.docs[:k]

        return _Dense()

    def delete_collection(self) -> None:
        self.deleted_collection = True
        self.docs.clear()


class FakeLoader:
    def is_supported_format(self, path: str) -> bool:
        return Path(path).suffix.lstrip(".").lower() in {"md", "txt"}

    def get_file_extension(self, path: str) -> str:
        return Path(path).suffix.lstrip(".").lower()

    def load_bytes(self, content: bytes, filename: str, mime_type: str = "text/plain"):
        text = content.decode("utf-8")
        parts = [p.strip() for p in text.split("\n---\n") if p.strip()]
        return [
            FakeDocument(page_content=part, metadata={"source": filename, "page": i + 1})
            for i, part in enumerate(parts)
        ]


def fake_splitter(documents, chunk_size=1000, chunk_overlap=100):
    chunks = []
    for doc in documents:
        chunks.append(FakeDocument(page_content=doc.page_content, metadata=dict(doc.metadata)))
    for idx, chunk in enumerate(chunks):
        chunk.metadata.update({"chunk_id": idx, "total_chunks": len(chunks), "chunk_size": len(chunk.page_content)})
    return chunks


def test_ingest_bytes_preserves_metadata_and_deduplicates(tmp_path):
    store = FakeVectorStore()
    service = IngestionService(
        loader=FakeLoader(),
        persist_dir=str(tmp_path / "chroma"),
        vector_store=store,
        splitter_fn=fake_splitter,
    )

    payload = b"Section A\n---\nSection B"
    first = service.ingest_bytes(payload, "notes.md", mime_type="text/markdown")
    assert not first.skipped_duplicate
    assert first.chunks_added == 2
    assert first.total_chunks_in_store == 2
    assert store.docs[0].metadata["page"] == 1
    assert store.docs[1].metadata["page"] == 2
    assert store.docs[0].metadata["content_hash"] == first.content_hash

    second = service.ingest_bytes(payload, "renamed_copy.md", mime_type="text/markdown")
    assert second.skipped_duplicate
    assert second.chunks_added == 0
    assert second.total_chunks_in_store == 2
    assert second.content_hash == first.content_hash


def test_ingest_bytes_rejects_unsupported_extension_before_store_touch(tmp_path):
    store = FakeVectorStore()
    service = IngestionService(
        loader=FakeLoader(),
        persist_dir=str(tmp_path / "chroma"),
        vector_store=store,
        splitter_fn=fake_splitter,
    )

    with pytest.raises(ValueError, match="Unsupported file type"):
        service.ingest_bytes(b"oops", "binary.exe")
    assert store.docs == []


def test_clear_deletes_collection_and_contents_keeping_mount_dir(tmp_path):
    persist_dir = tmp_path / "chroma"
    persist_dir.mkdir()
    (persist_dir / "nested").mkdir()
    (persist_dir / "nested" / "file.bin").write_bytes(b"data")
    (persist_dir / "chroma.sqlite3").write_bytes(b"db")

    store = FakeVectorStore()
    service = IngestionService(
        loader=FakeLoader(),
        persist_dir=str(persist_dir),
        vector_store=store,
        splitter_fn=fake_splitter,
    )
    service.clear()

    assert store.deleted_collection
    assert persist_dir.is_dir()
    assert list(persist_dir.iterdir()) == []


def test_get_retriever_returns_hybrid_or_dense_mode(tmp_path):
    store = FakeVectorStore()
    service = IngestionService(
        loader=FakeLoader(),
        persist_dir=str(tmp_path / "chroma"),
        vector_store=store,
        splitter_fn=fake_splitter,
    )
    service.ingest_bytes(b"Alpha overview\n---\nExact identifier SHA-256 note", "spec.md")

    hybrid = service.get_retriever(k=2, hybrid=True)
    assert hybrid.retrieval_mode.startswith("hybrid_rrf")
    hits = hybrid.invoke("SHA-256")
    assert any("SHA-256" in d.page_content for d in hits)

    dense = service.get_retriever(k=2, hybrid=False)
    assert not hasattr(dense, "retrieval_mode")
