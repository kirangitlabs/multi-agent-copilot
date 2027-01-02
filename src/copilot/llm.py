"""LLM provider configuration and LangSmith observability setup."""

from __future__ import annotations

import os
from typing import Any

from copilot.config import Settings


def configure_langsmith(settings: Settings) -> bool:
    """Propagate LangSmith tracing env vars when enabled and API key is present."""
    if settings.langchain_tracing_v2 and settings.langchain_api_key.strip():
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key.strip()
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        return True
    return False


def resolve_llm_provider(settings: Settings) -> str:
    """Resolve effective LLM provider: 'gemini' or 'fallback'."""
    requested = settings.llm_provider.strip().lower()
    has_gemini_key = bool(settings.gemini_api_key.strip())

    if requested == "fallback":
        return "fallback"
    if requested == "gemini":
        if not has_gemini_key:
            raise ValueError(
                "LLM_PROVIDER is set to 'gemini' but GEMINI_API_KEY is empty. "
                "Set GEMINI_API_KEY in .env or use LLM_PROVIDER=auto."
            )
        return "gemini"
    return "gemini" if has_gemini_key else "fallback"


def build_chat_model(settings: Settings, temperature: float = 0.0) -> Any | None:
    """Instantiate ChatGoogleGenerativeAI when Gemini is active, else return None."""
    provider = resolve_llm_provider(settings)
    if provider == "fallback":
        return None

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key.strip(),
        temperature=temperature,
        convert_system_message_to_human=True,
    )


def extract_text_content(response: Any) -> str:
    """Safely extract plain string content from a LangChain AIMessage or string."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()
