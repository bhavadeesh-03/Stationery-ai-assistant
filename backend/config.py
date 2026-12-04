"""
Configuration loader and validator for PaperNest AI.

This module reads environment variables from the `.env` file at the project root
and validates that required secrets (like GROQ_API_KEY) are present before the
backend starts. Keeping configuration in one place prevents secrets from being
hard-coded or accidentally exposed to the frontend browser.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root is one level above the `backend/` folder
BASE_DIR: Path = Path(__file__).resolve().parent.parent
ENV_PATH: Path = BASE_DIR / ".env"

# Known placeholder values that should not be accepted as a real API key
_PLACEHOLDER_KEYS = {
    "",
    "your_real_key_here",
    "your_groq_api_key_here",
    "changeme",
}


class ConfigurationError(RuntimeError):
    """Raised when required backend configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated application settings (safe to pass around the backend)."""

    groq_api_key: str
    groq_model: str
    database_path: Path
    chroma_dir: Path
    data_dir: Path

    def __repr__(self) -> str:
        # Mask the API key so it is never accidentally printed in logs
        return (
            f"Settings(groq_api_key='***REDACTED***', "
            f"groq_model={self.groq_model!r}, "
            f"database_path={str(self.database_path)!r}, "
            f"chroma_dir={str(self.chroma_dir)!r})"
        )


def load_settings(env_path: Path | None = None, require_api_key: bool = True) -> Settings:
    """
    Load settings from `.env` and environment variables.

    Args:
        env_path: Optional custom path to a `.env` file (useful in tests).
        require_api_key: When True, raises ConfigurationError if GROQ_API_KEY
            is missing or still set to a placeholder.
    """
    target_env = env_path or ENV_PATH
    if target_env.exists():
        # override=False means real OS environment variables take priority if set
        load_dotenv(dotenv_path=target_env, override=False)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if require_api_key and api_key.lower() in _PLACEHOLDER_KEYS:
        raise ConfigurationError(
            "GROQ_API_KEY is missing or still set to a placeholder. "
            "Copy `.env.example` to `.env` and set your real Groq API key."
        )

    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"

    data_dir = BASE_DIR / "data"
    database_path = Path(os.getenv("DATABASE_PATH", str(data_dir / "papernest.db")))
    chroma_dir = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))

    return Settings(
        groq_api_key=api_key,
        groq_model=groq_model,
        database_path=database_path,
        chroma_dir=chroma_dir,
        data_dir=data_dir,
    )
