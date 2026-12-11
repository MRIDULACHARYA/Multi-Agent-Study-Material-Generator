"""FAISS vector store creation, persistence, and loading."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import faiss  # noqa: F401  # Preload FAISS native extension before HTTP/crypto/SDK DLLs on Windows
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config.settings import get_settings
from src.llm.gemini_factory import get_gemini_embeddings


def build_faiss_index(
    chunks: list[Document],
    embeddings: Optional[Embeddings] = None,
) -> FAISS:
    """Build an in-memory FAISS vector store from chunked Documents."""
    if not chunks:
        raise ValueError("Cannot build FAISS index from an empty chunk list.")

    embedder = embeddings or get_gemini_embeddings()
    return FAISS.from_documents(chunks, embedder)


def save_faiss_index(
    vector_store: FAISS,
    index_dir: Optional[Path | str] = None,
) -> Path:
    """Persist a FAISS vector store to disk and return its directory path."""
    target_dir = Path(index_dir) if index_dir else get_settings().faiss_index_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(target_dir))
    return target_dir


def load_faiss_index(
    index_dir: Optional[Path | str] = None,
    embeddings: Optional[Embeddings] = None,
) -> FAISS:
    """Load a previously persisted FAISS vector store from disk."""
    target_dir = Path(index_dir) if index_dir else get_settings().faiss_index_dir
    if not target_dir.exists():
        raise FileNotFoundError(f"FAISS index directory not found: {target_dir}")

    embedder = embeddings or get_gemini_embeddings()
    return FAISS.load_local(
        str(target_dir),
        embedder,
        allow_dangerous_deserialization=True,
    )
