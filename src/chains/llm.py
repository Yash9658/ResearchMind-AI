"""Lazy cached LLM factories so modules can be imported without OPENAI_API_KEY."""
from functools import lru_cache
from langchain_openai import ChatOpenAI
from src.config import LLM_TEMPERATURE, OPENAI_MODEL


@lru_cache(maxsize=4)
def get_chat_llm(model: str | None = None, temperature: float | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or OPENAI_MODEL,
        temperature=LLM_TEMPERATURE if temperature is None else temperature,
    )
