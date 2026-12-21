"""Multi-format document loader supporting 15 document, data, and code formats."""
import hashlib
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Union

if TYPE_CHECKING:
    from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (
    "pdf", "docx", "doc", "csv", "xlsx", "xls",
    "txt", "md", "json", "yaml", "yml",
    "py", "js", "html", "xml",
)

TEXT_FORMATS = {"txt", "md", "json", "yaml", "yml", "py", "js", "html", "xml"}


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters to prevent path traversal."""
    base_name = Path(filename or "upload.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    return cleaned or "upload.txt"


def compute_sha256(data: bytes) -> str:
    """Return hex-encoded SHA-256 digest of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


class MultiFormatDocumentLoader:
    """Loads 15 document, spreadsheet, config, and source-code formats safely."""

    def __init__(self):
        self.text_formats = set(TEXT_FORMATS)
        self.supported_extensions = set(SUPPORTED_EXTENSIONS)

    def get_file_extension(self, file_path: Union[str, Path]) -> str:
        return Path(file_path).suffix.lstrip(".").lower()

    def is_supported_format(self, file_path: Union[str, Path]) -> bool:
        return self.get_file_extension(file_path) in self.supported_extensions

    def get_supported_extensions(self) -> List[str]:
        return sorted(self.supported_extensions)

    def _load_xlsx(self, file_path: Path) -> List["Document"]:
        """Load .xlsx workbooks via lightweight openpyxl without requiring PyTorch/OCR."""
        import openpyxl
        from langchain_core.documents import Document

        workbook = openpyxl.load_workbook(str(file_path), data_only=True, read_only=True)
        documents: List[Document] = []
        try:
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                rows: List[str] = []
                for row in sheet.iter_rows(values_only=True):
                    if any(cell is not None for cell in row):
                        rows.append(" | ".join("" if cell is None else str(cell) for cell in row))
                if rows:
                    documents.append(
                        Document(
                            page_content="\n".join(rows),
                            metadata={"sheet": sheet_name},
                        )
                    )
        finally:
            workbook.close()
        return documents

    def _build_loader(self, file_path: Path, extension: str):
        # Lazy imports keep lightweight environments and tests fast.
        from langchain_community.document_loaders import (
            CSVLoader,
            Docx2txtLoader,
            PyPDFLoader,
            TextLoader,
        )

        if extension == "pdf":
            return PyPDFLoader(str(file_path))
        if extension in {"docx", "doc"}:
            return Docx2txtLoader(str(file_path))
        if extension == "csv":
            return CSVLoader(str(file_path), encoding="utf-8")
        if extension == "xls":
            try:
                from langchain_community.document_loaders import UnstructuredExcelLoader
            except ImportError as exc:
                raise RuntimeError(
                    "Legacy .xls files require optional 'unstructured' dependencies; convert to .xlsx or install requirements.txt."
                ) from exc
            return UnstructuredExcelLoader(str(file_path))
        if extension in self.text_formats:
            return TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
        raise ValueError(f"Unsupported file type: {extension}")

    def load_document(self, file_path: Union[str, Path]) -> List["Document"]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        extension = self.get_file_extension(path)
        if not self.is_supported_format(path):
            raise ValueError(f"Unsupported file type: {extension}")

        raw_bytes = path.read_bytes()
        content_hash = compute_sha256(raw_bytes)
        file_size = len(raw_bytes)

        logger.info("Loading document: %s (format: %s, %d bytes)", path.name, extension, file_size)

        if extension == "xlsx":
            documents = self._load_xlsx(path)
        else:
            loader = self._build_loader(path, extension)
            documents = loader.load()

        for doc in documents:
            doc.metadata.update(
                {
                    "source": path.name,
                    "file_type": extension,
                    "file_name": path.name,
                    "file_size": file_size,
                    "content_hash": content_hash,
                }
            )

        logger.info("Loaded %d document section(s) from %s", len(documents), path.name)
        return documents

    def load_bytes(self, content: bytes, filename: str, mime_type: str = "application/octet-stream") -> List["Document"]:
        """Safely persist raw bytes to a temp file, parse them, and delete the temp file."""
        safe_name = sanitize_filename(filename)
        extension = self.get_file_extension(safe_name)

        if not self.is_supported_format(safe_name):
            raise ValueError(f"Unsupported file type: .{extension or 'unknown'}")

        stem = Path(safe_name).stem[:40] or "upload"
        content_hash = compute_sha256(content)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=f".{extension}",
                prefix=f"rm_{stem}_",
            ) as tmp_file:
                tmp_file.write(content)
                tmp_path = tmp_file.name

            documents = self.load_document(tmp_path)
            for doc in documents:
                doc.metadata.update(
                    {
                        "source": safe_name,
                        "original_filename": safe_name,
                        "file_name": safe_name,
                        "upload_size": len(content),
                        "upload_type": mime_type,
                        "content_hash": content_hash,
                    }
                )
            return documents
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.warning("Could not remove temporary file: %s", tmp_path)

    def load_multiple_documents(self, file_paths: List[Union[str, Path]]) -> List["Document"]:
        all_documents: List["Document"] = []
        failed_files: List[str] = []

        for file_path in file_paths:
            try:
                all_documents.extend(self.load_document(file_path))
            except Exception as exc:
                logger.warning("Failed to load %s: %s", file_path, exc)
                failed_files.append(str(file_path))

        if failed_files:
            logger.warning("Failed to load %d file(s): %s", len(failed_files), failed_files)

        return all_documents

    def get_document_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        path = Path(file_path)
        if not path.exists():
            return {"error": "File not found"}
        extension = self.get_file_extension(path)
        return {
            "file_name": path.name,
            "file_path": str(path),
            "file_extension": extension,
            "file_size": path.stat().st_size,
            "is_supported": self.is_supported_format(path),
        }


def load_document(file_path: Union[str, Path]) -> List["Document"]:
    return MultiFormatDocumentLoader().load_document(file_path)


MultiModalDocumentLoader = MultiFormatDocumentLoader
