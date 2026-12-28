"""Answer generation chain with source attribution (lazy initialization)."""
from functools import lru_cache
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from src.chains.llm import get_chat_llm

SYSTEM_PROMPT = """You are an expert research assistant answering questions strictly from provided context documents.

GUIDELINES:
1. Base every factual claim on the provided context documents; do not fabricate details.
2. Start with a direct, concise answer followed by supporting specifics from the context.
3. Attribute information clearly (e.g., referencing the source filename or web search result).
4. Never borrow facts from unrelated or similarly-named external projects or entities when answering about the uploaded document.
5. If the context does not contain enough information, state explicitly: "I could not find this detail in the provided context" and note what is missing."""

HUMAN_PROMPT = """CONTEXT DOCUMENTS:
{context}

USER QUESTION:
{question}

Provide a clear, accurate, well-structured answer grounded in the context above."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)


@lru_cache(maxsize=1)
def get_generate_chain():
    llm = get_chat_llm()
    return PROMPT | llm | StrOutputParser()
