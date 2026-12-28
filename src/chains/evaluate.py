"""Retrieved chunk relevance evaluator chain (lazy initialization)."""
from functools import lru_cache
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from src.chains.llm import get_chat_llm


class EvaluateDocs(BaseModel):
    """Structured output assessing whether a retrieved chunk is relevant to a query."""

    score: str = Field(
        description="Whether the document chunk is relevant to the question - 'yes' if sufficient, 'no' if insufficient"
    )
    relevance_score: float = Field(
        default=0.5,
        description="Relevance score between 0.0 and 1.0 indicating how well the document matches the query",
        ge=0.0,
        le=1.0,
    )
    coverage_assessment: str = Field(
        default="",
        description="Assessment of how well the document covers the query requirements",
    )
    missing_information: str = Field(
        default="",
        description="Description of key information missing from the document (if any)",
    )


SYSTEM_PROMPT = """You are an expert document relevance evaluator for a RAG system.
Assess whether the retrieved document chunk contains relevant information to answer the user's query.

Score 'yes' if the chunk directly supports or helps answer the query (even partially for multi-part questions); score 'no' if it is off-topic, merely mentions a similar name without answering the query, or comes from an unrelated project/entity.
Also provide a 0.0-1.0 relevance_score, coverage_assessment, and missing_information."""

EVALUATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """USER QUERY:
{question}

RETRIEVED DOCUMENT:
{document}

Provide score ('yes'/'no'), relevance_score (0.0-1.0), coverage_assessment, and missing_information.""",
        ),
    ]
)


@lru_cache(maxsize=1)
def get_evaluate_docs_chain():
    llm = get_chat_llm()
    return EVALUATE_PROMPT | llm.with_structured_output(EvaluateDocs)
