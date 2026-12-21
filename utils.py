"""Utility functions for ResearchMind-AI."""
import hashlib
import os
import shutil
from config import CHROMA_PERSIST_DIR


def clear_chroma_db():
    """Clear persisted ChromaDB data directory for a fresh start."""
    if os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    import streamlit as st

    if "processed_file" not in st.session_state:
        st.session_state.processed_file = None
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "graph_instance" not in st.session_state:
        st.session_state.graph_instance = None
    if "db_cleared" not in st.session_state:
        st.session_state.db_cleared = False


def get_file_key(uploaded_file):
    """Generate a content-based SHA-256 key for an uploaded file."""
    if uploaded_file is None:
        return None
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable units."""
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} bytes"
