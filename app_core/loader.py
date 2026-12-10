"""Knowledge base document loader (Markdown, text, and PDF) with overlapping chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pymupdf


@dataclass(frozen=True)
class SourceDocument:
    """Extracted document unit (Markdown file or PDF page) with provenance."""

    source: str
    location_label: str  # e.g. "sec.1" or "p.2"
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """Overlapping text chunk ready for ChromaDB indexing."""

    chunk_id: str
    source: str
    location_label: str
    chunk_index: int
    text: str


def _normalize_text(raw: str) -> str:
    cleaned = raw.replace("\x00", "").replace("\r\n", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_markdown_or_text(path: Path) -> list[SourceDocument]:
    """Load a Markdown or plain-text file, splitting cleanly by top-level ## sections if large."""
    raw = _normalize_text(path.read_text(encoding="utf-8"))
    if not raw:
        raise ValueError(f"Document '{path.name}' is empty.")

    sections = re.split(r"(?m)^(?=##\s+)", raw)
    docs: list[SourceDocument] = []
    for idx, sec in enumerate(sections, start=1):
        piece = sec.strip()
        if piece:
            docs.append(
                SourceDocument(
                    source=path.name,
                    location_label=f"sec.{idx}",
                    text=piece,
                )
            )
    return docs or [SourceDocument(source=path.name, location_label="sec.1", text=raw)]


def load_pdf_bytes(pdf_bytes: bytes, source_name: str) -> list[SourceDocument]:
    """Extract non-empty pages from PDF bytes using PyMuPDF."""
    if not pdf_bytes:
        raise ValueError(f"PDF '{source_name}' is empty.")
    docs: list[SourceDocument] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for idx, page in enumerate(pdf, start=1):
            text = _normalize_text(page.get_text("text"))
            if text:
                docs.append(
                    SourceDocument(
                        source=source_name,
                        location_label=f"p.{idx}",
                        text=text,
                    )
                )
    if not docs:
        raise ValueError(f"No extractable text found in PDF '{source_name}'.")
    return docs


def load_knowledge_base(kb_dir: Path | str) -> list[SourceDocument]:
    """Load all .md, .txt, and .pdf files from a knowledge-base directory."""
    dir_path = Path(kb_dir)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {dir_path}")

    files = sorted(
        p for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    if not files:
        raise FileNotFoundError(f"No .md, .txt, or .pdf files found in {dir_path}")

    all_docs: list[SourceDocument] = []
    for file_path in files:
        if file_path.suffix.lower() == ".pdf":
            all_docs.extend(load_pdf_bytes(file_path.read_bytes(), file_path.name))
        else:
            all_docs.extend(load_markdown_or_text(file_path))
    return all_docs


def _find_split_end(text: str, start: int, target_end: int) -> int:
    if target_end >= len(text):
        return len(text)
    window_start = max(start + (target_end - start) // 2, start + 1)
    for sep in ("\n\n", ". ", "\n", " "):
        pos = text.rfind(sep, window_start, target_end)
        if pos != -1:
            return pos + (1 if sep == ". " else 0)
    return target_end


def split_text_with_overlap(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[str]:
    """Split text into overlapping segments of up to chunk_size characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        target_end = min(start + chunk_size, n)
        end = _find_split_end(cleaned, start, target_end)
        if end <= start:
            end = target_end
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(end - chunk_overlap, start + 1)
        while next_start < n and cleaned[next_start].isspace():
            next_start += 1
        start = next_start
    return chunks


def chunk_documents(
    docs: Sequence[SourceDocument],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Split SourceDocument objects into DocumentChunk objects with deterministic IDs."""
    chunks: list[DocumentChunk] = []
    for doc in docs:
        pieces = split_text_with_overlap(
            doc.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, piece in enumerate(pieces, start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.source}::{doc.location_label}::c{idx}",
                    source=doc.source,
                    location_label=doc.location_label,
                    chunk_index=idx,
                    text=piece,
                )
            )
    return chunks
