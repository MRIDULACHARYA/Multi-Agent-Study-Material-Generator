"""Centralized factory for Gemini LLM and embedding models."""

from __future__ import annotations

import os
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from config.settings import get_settings


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve and export GEMINI_API_KEY for downstream SDKs."""
    settings = get_settings()
    key = api_key or settings.require_gemini_key()
    os.environ.setdefault("GEMINI_API_KEY", key)
    os.environ.setdefault("GOOGLE_API_KEY", key)
    return key


def get_gemini_llm(
    model: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured LangChain ChatGoogleGenerativeAI client."""
    settings = get_settings()
    resolved_key = _resolve_api_key(api_key)
    return ChatGoogleGenerativeAI(
        model=model or settings.gemini_model,
        temperature=temperature,
        google_api_key=resolved_key,
    )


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


def get_crewai_gemini_model_id(model: Optional[str] = None) -> str:
    """Return the LiteLLM-compatible Gemini model string for CrewAI agents."""
    settings = get_settings()
    name = model or settings.gemini_model
    return name if name.startswith("gemini/") else f"gemini/{name}"
