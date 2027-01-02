"""Tests for LLM provider resolution and text extraction helpers."""

import pytest

from copilot.config import Settings
from copilot.llm import extract_text_content, resolve_llm_provider


def test_resolve_llm_provider_auto_without_key() -> None:
    """Auto mode without GEMINI_API_KEY should resolve to fallback."""
    settings = Settings(llm_provider="auto", gemini_api_key="")
    assert resolve_llm_provider(settings) == "fallback"


def test_resolve_llm_provider_auto_with_key() -> None:
    """Auto mode with GEMINI_API_KEY should resolve to gemini."""
    settings = Settings(llm_provider="auto", gemini_api_key="test-key-123")
    assert resolve_llm_provider(settings) == "gemini"


def test_resolve_llm_provider_gemini_requires_key() -> None:
    """Explicit gemini mode without a key should fail clearly."""
    settings = Settings(llm_provider="gemini", gemini_api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        resolve_llm_provider(settings)


def test_extract_text_content_handles_string_and_blocks() -> None:
    """extract_text_content should handle strings and multimodal content lists."""

    class FakeMsg:
        def __init__(self, content: object) -> None:
            self.content = content

    assert extract_text_content(FakeMsg("  hello world  ")) == "hello world"
    assert extract_text_content(FakeMsg([{"text": "part 1"}, "part 2"])) == "part 1\npart 2"
