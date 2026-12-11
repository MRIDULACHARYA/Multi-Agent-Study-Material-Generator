"""Semantic retrieval over FAISS returning citation-ready passages."""

from __future__ import annotations

from typing import Optional

from langchain_community.vectorstores import FAISS
from pydantic import BaseModel, Field

from config.settings import get_settings


class RetrievedPassage(BaseModel):
    """Structured passage returned by semantic retrieval."""

    chunk_id: str
    content: str
    source: str
    page: int = Field(ge=1)
    score: float
    citation: str


class StudyMaterialRetriever:
    """High-level semantic retriever with deduplication and citation formatting."""

    def __init__(self, vector_store: FAISS, default_top_k: Optional[int] = None) -> None:
        self.vector_store = vector_store
        self.default_top_k = default_top_k or get_settings().rag_top_k

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedPassage]:
        """Retrieve top-K relevant passages with source, page number, and similarity score."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Retrieval query must not be empty.")

        k = top_k or self.default_top_k
        # Fetch slightly more candidates than k so deduplication still yields up to k unique chunks.
        raw_results = self.vector_store.similarity_search_with_score(clean_query, k=max(k * 2, k))

        seen_ids: set[str] = set()
        passages: list[RetrievedPassage] = []
        for doc, distance_score in raw_results:
            meta = doc.metadata or {}
            source = str(meta.get("source", "unknown.pdf"))
            page = int(meta.get("page", 1))
            chunk_id = str(meta.get("chunk_id", f"{source}::p{page}::{hash(doc.page_content)}"))
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)

            citation = str(meta.get("citation", f"[{source}, p. {page}]"))
            passages.append(
                RetrievedPassage(
                    chunk_id=chunk_id,
                    content=doc.page_content,
                    source=source,
                    page=page,
                    score=float(distance_score),
                    citation=citation,
                )
            )
            if len(passages) >= k:
                break

        return passages

    @staticmethod
    def format_context(passages: list[RetrievedPassage]) -> str:
        """Format retrieved passages into a numbered evidence block for downstream agents."""
        if not passages:
            return "No relevant passages retrieved."

        sections: list[str] = []
        for idx, passage in enumerate(passages, start=1):
            sections.append(
                f"--- Passage {idx} {passage.citation} (chunk_id={passage.chunk_id}, L2_distance={passage.score:.4f}) ---\n"
                f"{passage.content}"
            )
        return "\n\n".join(sections)
