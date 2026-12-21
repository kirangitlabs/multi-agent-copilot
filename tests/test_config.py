"""Tests for application configuration."""

import pytest

from copilot.config import DEFAULT_TICKERS, Settings


def test_default_tickers_count() -> None:
    """Default portfolio should contain 10 companies."""
    assert len(DEFAULT_TICKERS) == 10
    assert "JPM" in DEFAULT_TICKERS
    assert "AAPL" in DEFAULT_TICKERS


def test_require_sec_user_agent_rejects_placeholder() -> None:
    """Placeholder or empty SEC_USER_AGENT should raise ValueError."""
    settings = Settings(sec_user_agent="YourName your.email@example.com")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        settings.require_sec_user_agent()

    empty_settings = Settings(sec_user_agent="")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        empty_settings.require_sec_user_agent()


def test_require_sec_user_agent_rejects_missing_email() -> None:
    """User-Agent without an email address should be rejected."""
    settings = Settings(sec_user_agent="JaneDoe")
    with pytest.raises(ValueError, match="email"):
        settings.require_sec_user_agent()


def test_require_sec_user_agent_accepts_valid() -> None:
    """Valid SEC_USER_AGENT should be returned stripped."""
    settings = Settings(sec_user_agent="  JaneDoe jane@domain.com  ")
    assert settings.require_sec_user_agent() == "JaneDoe jane@domain.com"
