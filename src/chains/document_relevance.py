"""Document grounding evaluator chain (lazy initialization)."""
from functools import lru_cache
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from src.chains.llm import get_chat_llm


class DocumentRelevance(BaseModel):
    """Structured output indicating whether an answer is grounded in retrieved documents."""

    binary_score: bool = Field(
        description="Whether the answer is grounded in the documents - true if supported, false if not supported"
    )
    confidence: float = Field(
        default=0.5,
        description="Confidence score between 0.0 and 1.0 indicating how certain the evaluation is",
        ge=0.0,
        le=1.0,
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why the answer is or isn't grounded in the documents",
    )


SYSTEM_PROMPT = """You are an expert document relevance evaluator. Determine whether an LLM-generated answer is properly grounded in the provided source documents.

EVALUATION CRITERIA:
- The answer must be directly supported by information found in the source documents.
- Key facts, claims, and details should be traceable to the provided documents.
- The answer must not contradict the source documents or fabricate unsupported facts.
- Minor paraphrasing or reasonable synthesis from the documents is acceptable."""

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """SOURCE DOCUMENTS:
{documents}

LLM GENERATION TO EVALUATE:
{solution}

Return binary_score (true/false), confidence (0.0-1.0), and brief reasoning.""",
        ),
    ]
)


@lru_cache(maxsize=1)
def get_document_relevance_chain():
    llm = get_chat_llm()
    return RELEVANCE_PROMPT | llm.with_structured_output(DocumentRelevance)
