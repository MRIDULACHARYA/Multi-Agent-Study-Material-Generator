"""Phase 1 tests: PDF extraction, metadata-preserving chunking, FAISS indexing, and RAG retrieval."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from data.sample_docs.generate_samples import generate_all_samples
from src.rag.pdf_processor import extract_pdf_pages, load_and_chunk_pdfs
from src.rag.retriever import StudyMaterialRetriever
from src.rag.vector_store import build_faiss_index, load_faiss_index, save_faiss_index
from tests.helpers import DeterministicKeywordEmbeddings


@pytest.fixture(scope="session")
def sample_pdfs() -> list[Path]:
    paths = generate_all_samples()
    assert len(paths) == 2
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000
    return paths


def test_pdf_page_extraction_preserves_source_and_pages(sample_pdfs: list[Path]) -> None:
    rag_pdf, os_pdf = sample_pdfs

    rag_pages = extract_pdf_pages(rag_pdf)
    assert len(rag_pages) == 3
    assert [p.metadata["page"] for p in rag_pages] == [1, 2, 3]
    assert all(p.metadata["source"] == "retrieval_augmented_generation.pdf" for p in rag_pages)
    assert "[retrieval_augmented_generation.pdf, p. 2]" == rag_pages[1].metadata["citation"]

    # Verify raw bytes input (simulating Streamlit UploadedFile)
    os_bytes = os_pdf.read_bytes()
    os_pages = extract_pdf_pages(os_bytes, source_name="operating_systems_scheduling.pdf")
    assert len(os_pages) == 3
    assert [p.metadata["page"] for p in os_pages] == [1, 2, 3]
    assert "Coffman" in os_pages[2].page_content


def test_chunking_preserves_metadata_and_citations(sample_pdfs: list[Path]) -> None:
    chunks = load_and_chunk_pdfs(sample_pdfs, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 6

    for chunk in chunks:
        assert chunk.page_content.strip()
        assert chunk.metadata["source"] in {
            "retrieval_augmented_generation.pdf",
            "operating_systems_scheduling.pdf",
        }
        assert isinstance(chunk.metadata["page"], int) and chunk.metadata["page"] >= 1
        assert chunk.metadata["chunk_id"].startswith(chunk.metadata["source"])
        assert chunk.metadata["citation"] == f"[{chunk.metadata['source']}, p. {chunk.metadata['page']}]"


def test_faiss_index_save_load_and_semantic_retrieval(
    sample_pdfs: list[Path],
    tmp_path: Path,
) -> None:
    chunks = load_and_chunk_pdfs(sample_pdfs, chunk_size=600, chunk_overlap=120)
    embedder = DeterministicKeywordEmbeddings()

    store = build_faiss_index(chunks, embeddings=embedder)
    index_dir = save_faiss_index(store, index_dir=tmp_path / "faiss_test")
    assert (index_dir / "index.faiss").exists()
    assert (index_dir / "index.pkl").exists()

    reloaded = load_faiss_index(index_dir=index_dir, embeddings=embedder)
    retriever = StudyMaterialRetriever(reloaded, default_top_k=3)

    # Query 1: Deadlock / Coffman conditions -> should retrieve OS PDF page 3
    deadlock_results = retriever.retrieve("What are the four Coffman conditions for deadlock?")
    assert len(deadlock_results) == 3
    assert deadlock_results[0].source == "operating_systems_scheduling.pdf"
    assert deadlock_results[0].page == 3
    assert "[operating_systems_scheduling.pdf, p. 3]" in deadlock_results[0].citation

    # Query 2: FAISS & chunking -> should retrieve RAG PDF page 2
    faiss_results = retriever.retrieve("How does chunking and FAISS IndexFlatL2 embedding search work?")
    assert len(faiss_results) == 3
    assert any(
        r.source == "retrieval_augmented_generation.pdf" and r.page == 2 for r in faiss_results[:2]
    )

    formatted = retriever.format_context(deadlock_results)
    assert "Passage 1 [operating_systems_scheduling.pdf, p. 3]" in formatted


def test_llm_factories_and_settings_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Groq generation + Gemini embedding factory wiring and key validation."""
    from types import SimpleNamespace
    import json
    from pydantic import BaseModel

    from config.settings import Settings
    import src.llm.gemini_factory as gemini_factory
    from src.llm.groq_factory import (
        get_groq_client,
        get_groq_llm_config,
        invoke_groq_structured,
    )

    # Replicate Colab where real secrets may already exist in env/userdata.
    monkeypatch.setenv("GROQ_API_KEY", "gsk-live-colab-env-key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-live-colab-env-key")
    empty_groq = Settings(groq_api_key="", gemini_api_key="dummy-gemini")
    with pytest.raises(ValueError, match="GROQ_API_KEY is missing"):
        empty_groq.require_groq_key()

    empty_gemini = Settings(groq_api_key="dummy-groq", gemini_api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        empty_gemini.require_gemini_key()

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("config.settings._read_colab_secret", lambda _: None)
    with pytest.raises(ValueError, match="GROQ_API_KEY is missing"):
        Settings(_env_file=None).require_groq_key()

    default_settings = Settings(groq_api_key="gsk-dummy-test-key", gemini_api_key="test-dummy-key-for-init")
    assert default_settings.groq_model == "openai/gpt-oss-120b"
    assert default_settings.groq_base_url == "https://api.groq.com/openai/v1"
    assert default_settings.groq_max_completion_tokens == 8192
    assert default_settings.gemini_embedding_model == "models/gemini-embedding-001"
    assert not hasattr(gemini_factory, "get_gemini_llm")
    assert not hasattr(default_settings, "gemini_model")

    monkeypatch.setenv("GROQ_API_KEY", "gsk-dummy-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key-for-init")
    get_settings.cache_clear()
    try:
        groq_cfg = get_groq_llm_config(api_key="gsk-dummy-test-key")
        assert groq_cfg["model"] == "openai/gpt-oss-120b"
        assert groq_cfg["provider"] == "openai"
        assert groq_cfg["base_url"] == "https://api.groq.com/openai/v1"
        assert groq_cfg["max_completion_tokens"] == 8192

        client = get_groq_client(api_key="gsk-dummy-test-key")
        assert str(client.base_url).rstrip("/") == "https://api.groq.com/openai/v1"

        embeddings = gemini_factory.get_gemini_embeddings(api_key="test-dummy-key-for-init")
        assert embeddings.model == "models/gemini-embedding-001"

        class _MiniSchema(BaseModel):
            verdict: str

        from openai import LengthFinishReasonError

        calls: list[dict] = []

        def _parse_with_length_retry(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise LengthFinishReasonError(
                    completion=SimpleNamespace(usage=SimpleNamespace(completion_tokens=3072))  # type: ignore[arg-type]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=_MiniSchema(verdict="OK"),
                            content=json.dumps({"verdict": "OK"}),
                        )
                    )
                ]
            )

        fake_client = SimpleNamespace(
            beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=_parse_with_length_retry)))
        )
        parsed = invoke_groq_structured("test", _MiniSchema, client=fake_client)  # type: ignore[arg-type]
        assert parsed.verdict == "OK"
        assert len(calls) == 2
        assert calls[0]["max_completion_tokens"] == 8192
        assert calls[1]["max_completion_tokens"] == 8192
        assert "concise" in calls[1]["messages"][0]["content"].lower()
    finally:
        get_settings.cache_clear()


def test_live_gemini_embeddings_if_configured(sample_pdfs: list[Path]) -> None:
    """Runs live Gemini Embedding + FAISS retrieval when GEMINI_API_KEY is available."""
    settings = get_settings()
    key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not key or key == "your_gemini_api_key_here":
        pytest.skip("GEMINI_API_KEY not configured in local environment; skipping live API check.")

    from src.llm.gemini_factory import get_gemini_embeddings

    chunks = load_and_chunk_pdfs(sample_pdfs, chunk_size=700, chunk_overlap=120)
    embedder = get_gemini_embeddings()
    store = build_faiss_index(chunks, embeddings=embedder)
    retriever = StudyMaterialRetriever(store, default_top_k=3)

    results = retriever.retrieve("Explain the convoy effect in FCFS scheduling")
    assert results
    assert results[0].source == "operating_systems_scheduling.pdf"
    assert results[0].page == 2
