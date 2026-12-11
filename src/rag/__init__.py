"""RAG pipeline modules: PDF extraction, chunking, FAISS indexing, and retrieval."""

import faiss  # noqa: F401  # Preload native FAISS bindings before downstream SDKs

from src.rag.pdf_processor import extract_pdf_pages, load_and_chunk_pdfs
from src.rag.retriever import RetrievedPassage, StudyMaterialRetriever
from src.rag.vector_store import build_faiss_index, load_faiss_index, save_faiss_index

__all__ = [
    "extract_pdf_pages",
    "load_and_chunk_pdfs",
    "build_faiss_index",
    "save_faiss_index",
    "load_faiss_index",
    "RetrievedPassage",
    "StudyMaterialRetriever",
]
