"""Tests for Module A: configuration loading and secret safety."""

from pathlib import Path
import pytest

from backend.config import ConfigurationError, load_settings


def test_missing_api_key_raises_configuration_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Backend startup must fail clearly if GROQ_API_KEY is missing."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        load_settings(env_path=empty_env, require_api_key=True)


def test_placeholder_api_key_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A placeholder value from .env.example must not be treated as a real key."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    placeholder_env = tmp_path / ".env"
    placeholder_env.write_text("GROQ_API_KEY=your_real_key_here\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        load_settings(env_path=placeholder_env, require_api_key=True)


def test_valid_api_key_loads_and_repr_is_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid key loads cleanly and is never exposed in repr()."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    valid_env = tmp_path / ".env"
    valid_env.write_text("GROQ_API_KEY=gsk_test_secret_value\n", encoding="utf-8")

    settings = load_settings(env_path=valid_env, require_api_key=True)

    assert settings.groq_api_key == "gsk_test_secret_value"
    assert settings.groq_model == "llama-3.3-70b-versatile"
    assert "gsk_test_secret_value" not in repr(settings)
    assert "***REDACTED***" in repr(settings)
