"""Unit tests for multi-provider LLM & embedding resolution (Gemini free tier + OpenAI)."""
import pytest

pytest.importorskip("dotenv")

from src.chains.llm import (
    get_active_model_name,
    get_active_provider_or_none,
    get_google_api_key,
    resolve_provider,
)
from src.config import GEMINI_MODEL, OPENAI_MODEL


def _clear_keys(monkeypatch):
    for var in ("LLM_PROVIDER", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def test_auto_prefers_gemini_when_both_keys_exist(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai")
    assert resolve_provider() == "gemini"
    assert get_active_model_name() == GEMINI_MODEL


def test_gemini_api_key_alias_is_supported(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-alias")
    assert get_google_api_key() == "fake-gemini-alias"
    assert resolve_provider() == "gemini"


def test_auto_falls_back_to_openai(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai")
    assert resolve_provider() == "openai"
    assert get_active_model_name() == OPENAI_MODEL


def test_explicit_provider_and_missing_key_errors(monkeypatch):
    _clear_keys(monkeypatch)
    assert get_active_provider_or_none() is None
    assert get_active_model_name() == "unconfigured"

    with pytest.raises(RuntimeError, match="No LLM API key configured"):
        resolve_provider()

    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        resolve_provider()

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert resolve_provider() == "openai"

    monkeypatch.setenv("LLM_PROVIDER", "unknown_vendor")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        resolve_provider()
