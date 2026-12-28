"""Streamlit-free, bounded LangGraph agentic RAG workflow."""
import logging
import os
from typing import Any, Callable, Dict, Iterator, List, Optional

from src.config import MAX_GENERATION_RETRIES, MAX_WEB_SEARCHES, TAVILY_SEARCH_RESULTS
from src.state import GraphState

logger = logging.getLogger(__name__)


def extract_citations(documents: List[Any]) -> List[Dict[str, Any]]:
    """Build deduplicated, structured citations from retrieved document/web chunks."""
    citations: List[Dict[str, Any]] = []
    seen = set()

    for doc in documents or []:
        metadata = getattr(doc, "metadata", {}) or {}
        source_type = metadata.get("source_type", "document")
        source_name = (
            metadata.get("original_filename")
            or metadata.get("file_name")
            or metadata.get("source")
            or ("Web Search" if source_type == "web" else "Document")
        )
        chunk_id = metadata.get("chunk_id")
        url = metadata.get("url")
        key = (source_type, source_name, chunk_id, url)
        if key in seen:
            continue
        seen.add(key)

        entry: Dict[str, Any] = {
            "source_type": source_type,
            "source": source_name,
        }
        if chunk_id is not None:
            entry["chunk_id"] = chunk_id
        if url:
            entry["url"] = url
        citations.append(entry)

    return citations


def default_web_search(query: str, k: int = TAVILY_SEARCH_RESULTS) -> List[Any]:
    """Run Tavily web search with safe guards for missing keys or unexpected payloads."""
    from langchain_core.documents import Document

    if not os.getenv("TAVILY_API_KEY"):
        logger.warning("TAVILY_API_KEY is not set; skipping online web fallback.")
        return []

    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        client = TavilySearchResults(max_results=k)
        raw_results = client.invoke({"query": query})
        if not isinstance(raw_results, list):
            return []

        docs = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            url = item.get("url")
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": url or "tavily_web_search",
                        "source_type": "web",
                        "url": url,
                    },
                )
            )
        return docs
    except Exception as exc:
        logger.warning("Tavily web search failed: %s", exc)
        return []


class RAGPipeline:
    """
    Deterministic, testable LangGraph RAG engine.

    Fixes over the initial prototype:
    - Zero Streamlit coupling (reusable by FastAPI, Streamlit, eval script, and Pytest).
    - Dedicated `verify_answer` node so grounding/relevance evaluations persist in state.
    - Bounded retry counters prevent infinite hallucination/web-search loops.
    - Lazy chain loading prevents import-time crashes without API keys.
    - Graceful web fallback when TAVILY_API_KEY is missing or search fails.
    """

    def __init__(
        self,
        retriever: Any = None,
        evaluate_chain: Any = None,
        generate_chain: Any = None,
        doc_relevance_chain: Any = None,
        question_relevance_chain: Any = None,
        web_search_fn: Callable[[str, int], List[Any]] = default_web_search,
        max_generation_retries: int = MAX_GENERATION_RETRIES,
        max_web_searches: int = MAX_WEB_SEARCHES,
        tavily_results: int = TAVILY_SEARCH_RESULTS,
    ):
        self.retriever = retriever
        self._evaluate_chain = evaluate_chain
        self._generate_chain = generate_chain
        self._doc_relevance_chain = doc_relevance_chain
        self._question_relevance_chain = question_relevance_chain
        self._web_search_fn = web_search_fn
        self.max_generation_retries = max(0, max_generation_retries)
        self.max_web_searches = max(0, max_web_searches)
        self.tavily_results = tavily_results
        self._graph = None

    def _get_evaluate_chain(self):
        if self._evaluate_chain is None:
            from src.chains.evaluate import get_evaluate_docs_chain

            self._evaluate_chain = get_evaluate_docs_chain()
        return self._evaluate_chain

    def _get_generate_chain(self):
        if self._generate_chain is None:
            from src.chains.generate_answer import get_generate_chain

            self._generate_chain = get_generate_chain()
        return self._generate_chain

    def _get_doc_relevance_chain(self):
        if self._doc_relevance_chain is None:
            from src.chains.document_relevance import get_document_relevance_chain

            self._doc_relevance_chain = get_document_relevance_chain()
        return self._doc_relevance_chain

    def _get_question_relevance_chain(self):
        if self._question_relevance_chain is None:
            from src.chains.question_relevance import get_question_relevance_chain

            self._question_relevance_chain = get_question_relevance_chain()
        return self._question_relevance_chain

    def get_graph(self):
        if self._graph is None:
            self._graph = self._create_graph()
        return self._graph

    def _create_graph(self):
        from langgraph.graph import END, StateGraph

        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade_documents", self._evaluate)
        workflow.add_node("search_online", self._search_online)
        workflow.add_node("generate_answer", self._generate_answer)
        workflow.add_node("verify_answer", self._verify_answer)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self._route_after_grading,
            {
                "search_online": "search_online",
                "generate_answer": "generate_answer",
            },
        )
        workflow.add_edge("search_online", "generate_answer")
        workflow.add_edge("generate_answer", "verify_answer")
        workflow.add_conditional_edges(
            "verify_answer",
            self._route_after_verification,
            {
                "generate_answer": "generate_answer",
                "search_online": "search_online",
                "end": END,
            },
        )
        return workflow.compile()

    def _initial_state(self, question: str) -> GraphState:
        return {
            "question": question,
            "solution": "",
            "online_search": False,
            "documents": [],
            "search_method": "documents",
            "retrieval_mode": getattr(self.retriever, "retrieval_mode", "dense") if self.retriever is not None else "none",
            "document_evaluations": [],
            "document_relevance_score": None,
            "question_relevance_score": None,
            "citations": [],
            "generation_attempts": 0,
            "web_search_attempts": 0,
            "grounding_status": None,
            "next_action": "end",
            "error": None,
        }

    def process_question(self, question: str) -> Dict[str, Any]:
        graph = self.get_graph()
        result = graph.invoke(input=self._initial_state(question))
        return dict(result)

    def stream_question(self, question: str) -> Iterator[Dict[str, Any]]:
        """Yield node-by-node progress events followed by the final graph state."""
        graph = self.get_graph()
        merged: Dict[str, Any] = dict(self._initial_state(question))

        for update in graph.stream(input=self._initial_state(question), stream_mode="updates"):
            if not isinstance(update, dict):
                continue
            for node_name, node_output in update.items():
                if isinstance(node_output, dict):
                    merged.update(node_output)
                yield {
                    "event": "node",
                    "node": node_name,
                    "search_method": merged.get("search_method"),
                    "retrieval_mode": merged.get("retrieval_mode"),
                    "grounding_status": merged.get("grounding_status"),
                    "generation_attempts": merged.get("generation_attempts", 0),
                    "web_search_attempts": merged.get("web_search_attempts", 0),
                }

        yield {"event": "final", "result": merged}

    def _retrieve(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        if self.retriever is None:
            return {
                "documents": [],
                "online_search": True,
                "search_method": "online",
                "retrieval_mode": "none",
            }

        retrieval_mode = getattr(self.retriever, "retrieval_mode", "dense")
        try:
            documents = self.retriever.invoke(question)
            return {
                "documents": list(documents or []),
                "online_search": len(documents or []) == 0,
                "retrieval_mode": retrieval_mode,
            }
        except Exception as exc:
            logger.warning("Document retrieval failed; falling back to web search: %s", exc)
            return {
                "documents": [],
                "online_search": True,
                "search_method": "online",
                "retrieval_mode": retrieval_mode,
                "error": f"retrieval_failed: {exc}",
            }

    def _evaluate(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents = state.get("documents") or []

        if not documents:
            return {
                "documents": [],
                "online_search": True,
                "search_method": "online",
                "document_evaluations": [],
            }

        evaluate_chain = self._get_evaluate_chain()
        filtered_docs: List[Any] = []
        document_evaluations: List[Any] = []

        for doc in documents:
            content = getattr(doc, "page_content", str(doc))
            response = evaluate_chain.invoke({"question": question, "document": content})
            document_evaluations.append(response)
            score = str(getattr(response, "score", "")).strip().lower()
            if score == "yes":
                filtered_docs.append(doc)

        # Only trigger immediate web fallback when NO retrieved chunk is relevant.
        # Partial matches proceed to generate_answer; verify_answer still escalates
        # to hybrid web search if the retained docs fail to answer the question.
        needs_web = len(filtered_docs) == 0
        search_method = "online" if needs_web else "documents"
        return {
            "documents": filtered_docs,
            "online_search": needs_web,
            "search_method": search_method,
            "document_evaluations": document_evaluations,
        }

    def _route_after_grading(self, state: GraphState) -> str:
        needs_web = bool(state.get("online_search", False))
        used_web = int(state.get("web_search_attempts", 0))
        if needs_web and used_web < self.max_web_searches:
            return "search_online"
        return "generate_answer"

    def _search_online(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        existing_docs = list(state.get("documents") or [])
        web_attempts = int(state.get("web_search_attempts", 0)) + 1

        web_docs = self._web_search_fn(question, self.tavily_results)
        combined_docs = existing_docs + web_docs
        search_method = (
            "hybrid"
            if (existing_docs and web_docs)
            else ("online" if web_docs else ("documents" if existing_docs else "online"))
        )

        return {
            "documents": combined_docs,
            "search_method": search_method,
            "online_search": bool(web_docs),
            "web_search_attempts": web_attempts,
        }

    def _generate_answer(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents = list(state.get("documents") or [])
        attempts = int(state.get("generation_attempts", 0)) + 1

        if not documents:
            return {
                "solution": (
                    "I could not find enough relevant information in the indexed documents "
                    "or online search results to answer this question reliably."
                ),
                "citations": [],
                "generation_attempts": attempts,
                "grounding_status": "insufficient_context",
            }

        context_text = "\n\n".join(
            f"[Source: {(getattr(doc, 'metadata', {}) or {}).get('original_filename') or (getattr(doc, 'metadata', {}) or {}).get('source') or 'Document'}]\n"
            f"{getattr(doc, 'page_content', str(doc))}"
            for doc in documents
        )
        generate_chain = self._get_generate_chain()
        solution = generate_chain.invoke({"context": context_text, "question": question})

        return {
            "solution": solution,
            "citations": extract_citations(documents),
            "generation_attempts": attempts,
        }

    def _verify_answer(self, state: GraphState) -> Dict[str, Any]:
        """Dedicated node so evaluation scores are persisted inside GraphState."""
        question = state["question"]
        documents = list(state.get("documents") or [])
        solution = state.get("solution", "")
        gen_attempts = int(state.get("generation_attempts", 0))
        web_attempts = int(state.get("web_search_attempts", 0))

        if not documents:
            return {
                "grounding_status": "insufficient_context",
                "next_action": "end",
            }

        doc_text = "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in documents)
        doc_relevance_score = self._get_doc_relevance_chain().invoke(
            {"documents": doc_text, "solution": solution}
        )

        if getattr(doc_relevance_score, "binary_score", False):
            question_relevance_score = self._get_question_relevance_chain().invoke(
                {"question": question, "solution": solution}
            )
            if getattr(question_relevance_score, "binary_score", False):
                return {
                    "document_relevance_score": doc_relevance_score,
                    "question_relevance_score": question_relevance_score,
                    "grounding_status": "grounded",
                    "next_action": "end",
                }

            if web_attempts < self.max_web_searches:
                return {
                    "document_relevance_score": doc_relevance_score,
                    "question_relevance_score": question_relevance_score,
                    "grounding_status": "not_addressed",
                    "online_search": True,
                    "next_action": "search_online",
                }

            return {
                "document_relevance_score": doc_relevance_score,
                "question_relevance_score": question_relevance_score,
                "grounding_status": "not_addressed",
                "next_action": "end",
            }

        # Ungrounded generation — cap retries to prevent infinite loops / runaway token cost.
        if gen_attempts <= self.max_generation_retries:
            return {
                "document_relevance_score": doc_relevance_score,
                "grounding_status": "retrying_grounding",
                "next_action": "generate_answer",
            }

        return {
            "document_relevance_score": doc_relevance_score,
            "grounding_status": "ungrounded_max_retries",
            "next_action": "end",
        }

    def _route_after_verification(self, state: GraphState) -> str:
        return state.get("next_action") or "end"


class RAGWorkflow:
    """Backwards-compatible wrapper used by the Streamlit UI."""

    def __init__(self):
        self.pipeline = RAGPipeline()

    def set_retriever(self, retriever):
        self.pipeline.retriever = retriever

    def process_question(self, question: str):
        import streamlit as st

        if self.pipeline.retriever is None:
            self.pipeline.retriever = st.session_state.get("retriever")
        return self.pipeline.process_question(question)
