"""Configuration management for the Marginalia (RAG) application.

Loads secrets securely from environment variables (.env) or Streamlit Cloud
secrets (st.secrets), and centralizes all model, chunking, and storage settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Base project paths (resolved relative to this file so it works anywhere)
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
CHROMA_DB_DIR: Path = BASE_DIR / "chroma_db"
ENV_FILE_PATH: Path = BASE_DIR / ".env"

# Load environment variables from .env if the file exists (local development)
load_dotenv(dotenv_path=ENV_FILE_PATH)

PLACEHOLDER_API_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "YOUR_API_KEY",
}


class ConfigurationError(Exception):
    """Raised when required application configuration or API keys are missing."""


def ensure_directories() -> None:
    """Create required local storage folders if they do not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)


def _get_streamlit_secret(key: str) -> Optional[str]:
    """Safely read a key from Streamlit secrets without crashing locally."""
    try:
        import streamlit as st

        if key in st.secrets:
            value = str(st.secrets[key]).strip()
            return value if value else None
    except Exception:
        # Happens outside Streamlit runtime or when .streamlit/secrets.toml is absent.
        return None
    return None


def get_config_value(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read a configuration value from environment variables or Streamlit secrets.

    Priority order:
    1. OS environment variables / .env file
    2. Streamlit Cloud st.secrets
    3. Provided default value
    """
    env_value = os.getenv(key)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    secret_value = _get_streamlit_secret(key)
    if secret_value is not None:
        return secret_value

    return default


def get_google_api_key(require: bool = True) -> str:
    """Retrieve and validate the Google Gemini API key."""
    # Re-read .env with override=True so edits to .env take effect immediately
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    api_key = get_config_value("GOOGLE_API_KEY") or get_config_value("GEMINI_API_KEY") or ""

    if require and (not api_key or api_key in PLACEHOLDER_API_KEYS):
        raise ConfigurationError(
            "Missing or placeholder GOOGLE_API_KEY. "
            "Add your Gemini API key to the .env file locally "
            "(GOOGLE_API_KEY=your_actual_key) or configure it in "
            "Streamlit Cloud App Settings -> Secrets."
        )

    return api_key


@dataclass(frozen=True)
class Settings:
    """Immutable container for application and RAG pipeline settings."""

    google_api_key: str
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    temperature: float = 0.2
    chunk_size: int = 1200
    chunk_overlap: int = 150
    embedding_batch_size: int = 20
    embedding_batch_delay_seconds: float = 1.5
    retrieval_k: int = 4
    similarity_threshold: float = 0.35
    collection_name: str = "pdf_documents"
    data_dir: Path = DATA_DIR
    chroma_db_dir: Path = CHROMA_DB_DIR
    max_file_size_mb: int = 50
    max_files_per_upload: int = 10


def get_settings(require_api_key: bool = True) -> Settings:
    """Build and return validated application settings."""
    ensure_directories()

    api_key = get_google_api_key(require=require_api_key)
    llm_model = get_config_value("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite"
    embedding_model = (
        get_config_value("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        or "gemini-embedding-001"
    )

    return Settings(
        google_api_key=api_key,
        llm_model=llm_model,
        embedding_model=embedding_model,
    )
