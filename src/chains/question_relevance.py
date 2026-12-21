"""Question-answer relevance evaluator chain (lazy initialization)."""
from functools import lru_cache
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from src.chains.llm import get_chat_llm


class QuestionRelevance(BaseModel):
    """Structured output indicating whether a generated answer resolves the user's question."""

    binary_score: bool = Field(
        description="Whether the answer adequately addresses the question - true if relevant, false if not relevant"
    )
    relevance_score: float = Field(
        default=0.5,
        description="Relevance score between 0.0 and 1.0 indicating how well the answer addresses the question",
        ge=0.0,
        le=1.0,
    )
    completeness: str = Field(
        default="partial",
        description="Assessment of answer completeness: 'complete', 'partial', or 'minimal'",
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of the relevance assessment",
    )
    missing_aspects: str = Field(
        default="",
        description="Key aspects of the question not addressed in the answer (if any)",
    )


SYSTEM_PROMPT = """You are an expert question-answer relevance evaluator.
Determine whether the generated answer directly and accurately addresses the user's question.
Return binary_score (true/false), relevance_score (0.0-1.0), completeness ('complete'|'partial'|'minimal'), reasoning, and missing_aspects."""

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """USER QUESTION:
{question}

GENERATED ANSWER:
{solution}

Evaluate whether the answer adequately addresses the question.""",
        ),
    ]
)


@lru_cache(maxsize=1)
def get_question_relevance_chain():
    llm = get_chat_llm()
    return RELEVANCE_PROMPT | llm.with_structured_output(QuestionRelevance)
