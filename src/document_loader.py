"""
Multi-Format Document Loader for Streamlit App Integration
Handles loading various document types including PDFs, Word docs, Excel files, and text files
"""

from typing import TYPE_CHECKING, List
from pathlib import Path
import logging

from src.multimodal_loader import MultiFormatDocumentLoader as BaseMultiFormatLoader

if TYPE_CHECKING:
    from langchain_core.documents import Document

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StreamlitMultiFormatDocumentLoader:
    """Multi-format document loader with Streamlit integration"""
    
    def __init__(self):
        """Initialize with the base multi-format loader"""
        self.base_loader = BaseMultiFormatLoader()
    
    def load_document(self, file_path: str) -> List["Document"]:
        """Load a document from file path using the multi-format loader"""
        return self.base_loader.load_document(file_path)
    
    def load_uploaded_file(self, uploaded_file) -> List["Document"]:
        """Load a document from a Streamlit uploaded file safely via base_loader.load_bytes."""
        raw_bytes = uploaded_file.getvalue()
        mime_type = getattr(uploaded_file, "type", "unknown") or "unknown"
        logger.info("Processing uploaded file: %s (size: %d bytes)", uploaded_file.name, len(raw_bytes))

        try:
            documents = self.base_loader.load_bytes(raw_bytes, uploaded_file.name, mime_type=mime_type)
            for doc in documents:
                doc.metadata["processed_via"] = "streamlit_upload"
            logger.info("Successfully processed %s: %d section(s) extracted", uploaded_file.name, len(documents))
            return documents
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error processing uploaded file %s: %s", uploaded_file.name, str(e))
            raise Exception(f"Failed to process uploaded file {uploaded_file.name}: {str(e)}") from e
    
    def load_multiple_uploaded_files(self, uploaded_files) -> List["Document"]:
        """
        Loads multiple documents from Streamlit uploaded files
        
        Args:
            uploaded_files: List of Streamlit uploaded file objects
            
        Returns:
            List[Document]: Combined document chunks from all files
        """
        all_documents = []
        failed_files = []
        
        for uploaded_file in uploaded_files:
            try:
                documents = self.load_uploaded_file(uploaded_file)
                all_documents.extend(documents)
                logger.info(f"Successfully loaded {uploaded_file.name}")
            except Exception as e:
                logger.warning(f"Failed to load {uploaded_file.name}: {str(e)}")
                failed_files.append(uploaded_file.name)
        
        if failed_files:
            logger.warning(f"Failed to load {len(failed_files)} files: {failed_files}")
        
        logger.info(f"Total: {len(all_documents)} document chunks from {len(uploaded_files) - len(failed_files)} successful uploads")
        return all_documents
    
    def get_supported_extensions(self) -> List[str]:
        """Returns a list of supported file extensions"""
        return self.base_loader.get_supported_extensions()
    
    def get_supported_extensions_display(self) -> str:
        """Returns a formatted string of supported extensions for display"""
        extensions = self.get_supported_extensions()
        return ", ".join([f".{ext}" for ext in sorted(extensions)])
    
    def is_supported_file(self, filename: str) -> bool:
        """Checks if a filename has a supported extension"""
        return self.base_loader.is_supported_format(filename)
    
    def get_upload_info(self, uploaded_file) -> dict:
        """
        Gets information about an uploaded file
        
        Args:
            uploaded_file: Streamlit uploaded file object
            
        Returns:
            dict: File information including name, size, and type
        """
        file_extension = Path(uploaded_file.name).suffix.lstrip(".").lower()
        
        return {
            "filename": uploaded_file.name,
            "size": len(uploaded_file.getvalue()),
            "extension": file_extension,
            "is_supported": self.is_supported_file(uploaded_file.name),
            "type": uploaded_file.type if hasattr(uploaded_file, 'type') else 'unknown'
        }


# Convenience functions for backward compatibility
def load_document(file_path: str) -> List["Document"]:
    """
    Loads a single document from a file path
    
    Args:
        file_path: Path to the document file
        
    Returns:
        List[Document]: Document chunks from the file
    """
    loader = StreamlitMultiFormatDocumentLoader()
    return loader.load_document(file_path)


def load_uploaded_file(uploaded_file) -> List["Document"]:
    """
    Loads a document from a Streamlit uploaded file
    
    Args:
        uploaded_file: Streamlit uploaded file object
        
    Returns:
        List[Document]: Document chunks from the uploaded file
    """
    loader = StreamlitMultiFormatDocumentLoader()
    return loader.load_uploaded_file(uploaded_file)


# Create default loader instance for easy import
MultiModalDocumentLoader = StreamlitMultiFormatDocumentLoader
