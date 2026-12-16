"""Application configuration loader supporting .env files and Google Colab secrets."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env if present without overriding explicitly exported env vars.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _read_colab_secret(name: str) -> str | None:
    """Read a secret from Google Colab userdata if running inside Colab."""
    try:
        from google.colab import userdata  # type: ignore

        value = userdata.get(name)
        return value if value else None
    except Exception:
        return None


def resolve_secret(name: str, default: str = "") -> str:
    """Resolve a secret from environment variables first, then Colab userdata."""
    env_val = os.getenv(name)
    if env_val:
        return env_val
    colab_val = _read_colab_secret(name)
    if colab_val:
        os.environ[name] = colab_val
        return colab_val
    return default


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq API (Generation LLM for CrewAI agents and A2A specialist)
    groq_api_key: str = Field(default_factory=lambda: resolve_secret("GROQ_API_KEY", ""))
    groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")
    groq_max_completion_tokens: int = Field(default=8192, ge=1024, le=32768)

    # Gemini API (Embeddings only for RAG FAISS index)
    gemini_api_key: str = Field(default_factory=lambda: resolve_secret("GEMINI_API_KEY", ""))
    gemini_embedding_model: str = Field(default="models/gemini-embedding-001")

    # RAG settings
    rag_chunk_size: int = Field(default=800, ge=100, le=4000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=1000)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    faiss_index_dir: Path = Field(default=PROJECT_ROOT / "data" / "faiss_index")

    # A2A Specialist Server
    a2a_server_host: str = Field(default="127.0.0.1")
    a2a_server_port: int = Field(default=8001)
    a2a_server_url: str = Field(default="http://127.0.0.1:8001")
    a2a_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)

    # n8n Webhook
    n8n_webhook_url: str = Field(default="")
    n8n_webhook_secret: str = Field(default_factory=lambda: resolve_secret("N8N_WEBHOOK_SECRET", ""))

    # Email & IMAP Verification
    email_recipient: str = Field(default="")
    smtp_host: str = Field(default="smtp.gmail.com")
    smtp_port: int = Field(default=465)
    smtp_user: str = Field(default_factory=lambda: resolve_secret("SMTP_USER", ""))
    smtp_password: str = Field(default_factory=lambda: resolve_secret("SMTP_PASSWORD", ""))
    imap_host: str = Field(default="imap.gmail.com")
    imap_port: int = Field(default=993)
    imap_user: str = Field(default_factory=lambda: resolve_secret("IMAP_USER", ""))
    imap_password: str = Field(default_factory=lambda: resolve_secret("IMAP_PASSWORD", ""))
    imap_folder: str = Field(default="INBOX")
    execution_log_db_path: Path = Field(default=PROJECT_ROOT / "data" / "outputs" / "execution_logs.db")

    def require_groq_key(self) -> str:
        """Return the Groq API key or raise a clear configuration error."""
        key = (
            self.groq_api_key
            if "groq_api_key" in self.model_fields_set
            else (self.groq_api_key or resolve_secret("GROQ_API_KEY", ""))
        )
        if not key or key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is missing. Set it in .env, environment variables, or Google Colab Secrets."
            )
        return key

    def require_gemini_key(self) -> str:
        """Return the Gemini API key (used for embeddings) or raise a clear configuration error."""
        key = (
            self.gemini_api_key
            if "gemini_api_key" in self.model_fields_set
            else (self.gemini_api_key or resolve_secret("GEMINI_API_KEY", ""))
        )
        if not key or key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in .env, environment variables, or Google Colab Secrets."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
