"""Lazy multi-provider LLM & embedding factories (Google Gemini free tier + OpenAI)."""
import os
from functools import lru_cache
from typing import Optional

from src.config import (
    GEMINI_EMBEDDING_MODEL,
    GEMINI_MODEL,
    LLM_TEMPERATURE,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_MODEL,
)

SUPPORTED_PROVIDERS = ("gemini", "openai")


def get_google_api_key() -> Optional[str]:
    """Accept either GOOGLE_API_KEY (LangChain default) or GEMINI_API_KEY (AI Studio default)."""
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None


def resolve_provider(explicit: Optional[str] = None) -> str:
    """Resolve active provider from LLM_PROVIDER env var or whichever API key is configured."""
    choice = (explicit or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    if choice not in ("auto", *SUPPORTED_PROVIDERS):
        raise ValueError(f"Unsupported LLM_PROVIDER '{choice}'. Use one of: auto, gemini, openai.")

    has_gemini = bool(get_google_api_key())
    has_openai = bool(os.getenv("OPENAI_API_KEY"))

    if choice == "gemini":
        if not has_gemini:
            raise RuntimeError("LLM_PROVIDER=gemini requires GOOGLE_API_KEY (or GEMINI_API_KEY).")
        return "gemini"
    if choice == "openai":
        if not has_openai:
            raise RuntimeError("LLM_PROVIDER=openai requires OPENAI_API_KEY.")
        return "openai"

    # auto mode prefers free-tier Google Gemini when configured, else OpenAI.
    if has_gemini:
        return "gemini"
    if has_openai:
        return "openai"
    raise RuntimeError(
        "No LLM API key configured. Set GOOGLE_API_KEY (free tier from Google AI Studio) or OPENAI_API_KEY."
    )


def get_active_provider_or_none() -> Optional[str]:
    try:
        return resolve_provider()
    except (RuntimeError, ValueError):
        return None


def get_active_model_name(provider: Optional[str] = None) -> str:
    active = provider or get_active_provider_or_none()
    if active == "gemini":
        return GEMINI_MODEL
    if active == "openai":
        return OPENAI_MODEL
    return "unconfigured"


@lru_cache(maxsize=8)
def _build_chat_llm(provider: str, model: str, temperature: float):
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=get_google_api_key(),
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported provider: {provider}")


def get_chat_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    provider: Optional[str] = None,
):
    resolved = resolve_provider(provider)
    selected_model = model or (GEMINI_MODEL if resolved == "gemini" else OPENAI_MODEL)
    selected_temp = LLM_TEMPERATURE if temperature is None else temperature
    return _build_chat_llm(resolved, selected_model, selected_temp)


@lru_cache(maxsize=4)
def _build_embeddings(provider: str, model: str):
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=get_google_api_key(),
        )
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model)
    raise ValueError(f"Unsupported provider: {provider}")


def get_embeddings(provider: Optional[str] = None):
    resolved = resolve_provider(provider)
    model = GEMINI_EMBEDDING_MODEL if resolved == "gemini" else OPENAI_EMBEDDING_MODEL
    return _build_embeddings(resolved, model)
