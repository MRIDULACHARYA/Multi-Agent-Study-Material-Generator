"""PDF text extraction (page-wise) and metadata-preserving chunking."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Iterable, Optional, Union

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config.settings import get_settings

PdfSource = Union[str, Path, BinaryIO, bytes]


def _normalize_text(text: str) -> str:
    """Collapse excessive whitespace while preserving readable paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _open_pdf_reader(source: PdfSource, source_name: Optional[str] = None) -> tuple[PdfReader, str]:
    """Open a PdfReader from a file path, bytes, or binary stream and determine its filename."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        return PdfReader(str(path)), source_name or path.name

    if isinstance(source, bytes):
        return PdfReader(io.BytesIO(source)), source_name or "uploaded.pdf"

    # File-like object (e.g., Streamlit UploadedFile or io.BytesIO)
    inferred_name = getattr(source, "name", None)
    if hasattr(source, "seek"):
        source.seek(0)
    return PdfReader(source), source_name or (Path(inferred_name).name if inferred_name else "uploaded.pdf")


def extract_pdf_pages(source: PdfSource, source_name: Optional[str] = None) -> list[Document]:
    """Extract text page-by-page from a PDF, attaching 1-indexed page and source metadata."""
    reader, resolved_name = _open_pdf_reader(source, source_name=source_name)
    page_docs: list[Document] = []

    for page_index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _normalize_text(raw_text)
        if not cleaned:
            continue
        page_docs.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source": resolved_name,
                    "page": page_index,
                    "citation": f"[{resolved_name}, p. {page_index}]",
                },
            )
        )

    if not page_docs:
        raise ValueError(f"No extractable text found in PDF '{resolved_name}'.")

    return page_docs


def chunk_documents(
    pages: list[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[Document]:
    """Split page-level Documents into overlapping chunks while preserving source and page metadata."""
    if not pages:
        return []

    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.rag_chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.rag_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks = splitter.split_documents(pages)
    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown.pdf")
        page = chunk.metadata.get("page", 0)
        chunk.metadata["chunk_id"] = f"{source}::p{page}::c{idx}"
        chunk.metadata["citation"] = f"[{source}, p. {page}]"

    return chunks


def load_and_chunk_pdfs(
    sources: Iterable[PdfSource],
    source_names: Optional[Iterable[Optional[str]]] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[Document]:
    """Extract and chunk one or more PDF sources into citation-tagged Document chunks."""
    source_list = list(sources)
    if not source_list:
        raise ValueError("At least one PDF source must be provided.")

    names_list = list(source_names) if source_names is not None else [None] * len(source_list)
    if len(names_list) != len(source_list):
        raise ValueError("source_names length must match sources length.")

    all_pages: list[Document] = []
    for src, name in zip(source_list, names_list):
        all_pages.extend(extract_pdf_pages(src, source_name=name))

    return chunk_documents(
        all_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
