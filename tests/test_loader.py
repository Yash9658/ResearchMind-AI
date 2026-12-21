"""Unit tests for multi-format document loader and upload sanitization."""
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.multimodal_loader import (
    SUPPORTED_EXTENSIONS,
    MultiFormatDocumentLoader,
    compute_sha256,
    sanitize_filename,
)


def test_supported_extensions_count_and_contents():
    loader = MultiFormatDocumentLoader()
    exts = set(loader.get_supported_extensions())
    assert len(exts) == 15
    assert exts == set(SUPPORTED_EXTENSIONS)
    for required in ("pdf", "docx", "doc", "csv", "xlsx", "xls", "txt", "md", "json", "yaml", "yml", "py", "js", "html", "xml"):
        assert loader.is_supported_format(f"sample.{required}")
    assert not loader.is_supported_format("malware.exe")
    assert not loader.is_supported_format("archive.zip")


def test_sanitize_filename_prevents_path_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("../reports/Q4 final (v2).pdf") == "Q4_final__v2_.pdf"
    assert sanitize_filename("") == "upload.txt"
    assert sanitize_filename("safe_notes-1.md") == "safe_notes-1.md"


def test_compute_sha256_is_deterministic():
    first = compute_sha256(b"hello researchmind")
    second = compute_sha256(b"hello researchmind")
    different = compute_sha256(b"hello researchmind!")
    assert len(first) == 64
    assert first == second
    assert first != different


def test_load_bytes_rejects_unsupported_extension():
    loader = MultiFormatDocumentLoader()
    with pytest.raises(ValueError, match="Unsupported file type"):
        loader.load_bytes(b"binary", "payload.exe")


def test_load_bytes_cleans_up_temp_file_even_on_error():
    loader = MultiFormatDocumentLoader()
    seen_paths = []

    def failing_load(file_path):
        seen_paths.append(str(file_path))
        assert os.path.exists(file_path)
        raise RuntimeError("boom")

    with patch.object(loader, "load_document", side_effect=failing_load):
        with pytest.raises(RuntimeError, match="boom"):
            loader.load_bytes(b"sample text", "../../secret notes.txt")

    assert len(seen_paths) == 1
    assert not os.path.exists(seen_paths[0])


def test_load_bytes_attaches_metadata_and_cleans_temp_file():
    loader = MultiFormatDocumentLoader()
    fake_doc = SimpleNamespace(page_content="alpha", metadata={})
    seen_paths = []

    def ok_load(file_path):
        seen_paths.append(str(file_path))
        return [fake_doc]

    with patch.object(loader, "load_document", side_effect=ok_load):
        docs = loader.load_bytes(b"alpha", "../folder/notes.md", mime_type="text/markdown")

    assert len(docs) == 1
    assert docs[0].metadata["original_filename"] == "notes.md"
    assert docs[0].metadata["source"] == "notes.md"
    assert docs[0].metadata["upload_type"] == "text/markdown"
    assert docs[0].metadata["content_hash"] == compute_sha256(b"alpha")
    assert not os.path.exists(seen_paths[0])


def test_load_xlsx_with_openpyxl_without_unstructured():
    openpyxl = pytest.importorskip("openpyxl")
    pytest.importorskip("langchain_core")

    with tempfile.TemporaryDirectory() as tmp_dir:
        xlsx_path = Path(tmp_dir) / "metrics.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Benchmarks"
        ws.append(["Model", "Notes"])
        ws.append(["gpt-4o-mini", "fast"])
        wb.save(xlsx_path)

        loader = MultiFormatDocumentLoader()
        docs = loader.load_document(xlsx_path)

    assert len(docs) == 1
    assert docs[0].metadata["sheet"] == "Benchmarks"
    assert docs[0].metadata["file_type"] == "xlsx"
    assert "gpt-4o-mini | fast" in docs[0].page_content
