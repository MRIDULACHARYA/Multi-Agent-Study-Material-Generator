"""Phase 1 tests: PDF extraction, metadata-preserving chunking, FAISS indexing, and RAG retrieval."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from data.sample_docs.generate_samples import generate_all_samples
from src.rag.pdf_processor import extract_pdf_pages, load_and_chunk_pdfs
from src.rag.retriever import StudyMaterialRetriever
from src.rag.vector_store import build_faiss_index, load_faiss_index, save_faiss_index


class DeterministicKeywordEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline FAISS testing.

    Combines domain-concept projections with character trigram hashing so
    semantically related passages cluster predictably without network calls.
    """

    CONCEPTS = [
        ("rag", "retrieval", "augmented", "generation", "hallucination", "citation", "grounding"),
        ("faiss", "vector", "embedding", "chunk", "chunking", "index", "similarity", "overlap"),
        ("cpu", "scheduling", "fcfs", "sjf", "round", "robin", "quantum", "waiting", "convoy"),
        ("deadlock", "coffman", "mutual", "exclusion", "circular", "wait", "banker", "preemption"),
    ]
    HASH_DIMS = 64

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * (len(self.CONCEPTS) + self.HASH_DIMS)

        # Strong semantic concept signals
        for idx, keywords in enumerate(self.CONCEPTS):
            score = sum(lowered.count(kw) for kw in keywords)
            vec[idx] = float(score) * 3.0

        # Trigram hashing fallback for finer discrimination
        for i in range(max(len(lowered) - 2, 1)):
            tri = lowered[i : i + 3]
            digest = hashlib.md5(tri.encode("utf-8")).digest()
            bucket = len(self.CONCEPTS) + (digest[0] % self.HASH_DIMS)
            vec[bucket] += 0.25

        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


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

    empty_groq = Settings(groq_api_key="", gemini_api_key="dummy-gemini")
    with pytest.raises(ValueError, match="GROQ_API_KEY is missing"):
        empty_groq.require_groq_key()

    empty_gemini = Settings(groq_api_key="dummy-groq", gemini_api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        empty_gemini.require_gemini_key()

    default_settings = Settings(groq_api_key="gsk-dummy-test-key", gemini_api_key="test-dummy-key-for-init")
    assert default_settings.groq_model == "openai/gpt-oss-120b"
    assert default_settings.groq_base_url == "https://api.groq.com/openai/v1"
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

        client = get_groq_client(api_key="gsk-dummy-test-key")
        assert str(client.base_url).rstrip("/") == "https://api.groq.com/openai/v1"

        embeddings = gemini_factory.get_gemini_embeddings(api_key="test-dummy-key-for-init")
        assert embeddings.model == "models/gemini-embedding-001"

        class _MiniSchema(BaseModel):
            verdict: str

        fake_client = SimpleNamespace(
            beta=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        parse=lambda **_: SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(parsed=_MiniSchema(verdict="OK"), content=json.dumps({"verdict": "OK"})))]
                        )
                    )
                )
            )
        )
        parsed = invoke_groq_structured("test", _MiniSchema, client=fake_client)  # type: ignore[arg-type]
        assert parsed.verdict == "OK"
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
