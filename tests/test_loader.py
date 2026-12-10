"""Unit tests for app_core.loader."""

from __future__ import annotations

from pathlib import Path

from app_core.loader import chunk_documents, load_knowledge_base


def test_load_college_knowledge_base_and_chunk() -> None:
    kb_dir = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"
    docs = load_knowledge_base(kb_dir)
    sources = {d.source for d in docs}
    assert sources == {
        "01_admissions_and_fees.md",
        "02_academics_and_exams.md",
        "03_campus_hostel_library.md",
        "04_placements_and_clubs.md",
    }
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=80)
    assert len(chunks) >= 12
    assert all(len(c.text) <= 500 for c in chunks)
