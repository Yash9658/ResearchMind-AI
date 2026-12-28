"""State schema for the ResearchMind-AI LangGraph RAG workflow."""
from typing import Any, Dict, List, Optional, TypedDict


class GraphState(TypedDict, total=False):
    """State passed between LangGraph nodes."""

    question: str
    solution: str
    online_search: bool
    documents: List[Any]
    search_method: Optional[str]  # "documents" | "online" | "hybrid"
    retrieval_mode: Optional[str]  # "dense" | "hybrid_rrf" | "hybrid_rrf+flashrank" | "hybrid_rrf+cross_encoder"
    document_evaluations: List[Dict[str, Any]]
    document_relevance_score: Optional[Any]
    question_relevance_score: Optional[Any]
    citations: List[Dict[str, Any]]
    generation_attempts: int
    web_search_attempts: int
    grounding_status: Optional[str]  # "grounded" | "ungrounded_max_retries" | "insufficient_context" | "not_addressed"
    next_action: Optional[str]
    error: Optional[str]
