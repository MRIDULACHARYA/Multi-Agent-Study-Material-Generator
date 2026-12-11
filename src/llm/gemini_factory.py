"""Centralized factory for Gemini embedding models used by the FAISS RAG pipeline."""

from __future__ import annotations

import os
from typing import Optional

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config.settings import get_settings


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve and export GEMINI_API_KEY for Gemini embedding calls."""
    settings = get_settings()
    key = api_key or settings.require_gemini_key()
    os.environ.setdefault("GEMINI_API_KEY", key)
    os.environ.setdefault("GOOGLE_API_KEY", key)
    return key


def get_gemini_embeddings(
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> GoogleGenerativeAIEmbeddings:
    """Create a configured Gemini embedding client (no local GPU required)."""
    settings = get_settings()
    resolved_key = _resolve_api_key(api_key)
    return GoogleGenerativeAIEmbeddings(
        model=model or settings.gemini_embedding_model,
        google_api_key=resolved_key,
    )
