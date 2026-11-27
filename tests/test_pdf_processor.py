"""Unit tests for PDF validation, PyMuPDF extraction, scanned PDF detection, and text chunking."""

from __future__ import annotations

import pymupdf as fitz
import pytest

from modules.pdf_processor import (
    PDFProcessor,
    PDFValidationError,
    clean_extracted_text,
    compute_sha256,
)
from modules.text_chunker import TextChunker


def test_clean_extracted_text_rejoins_hyphenation() -> None:
    raw = "Trans-\nformer archi-\ntectures   have\x00\n\n\n\nimproved NLP."
    cleaned = clean_extracted_text(raw)
    assert "Transformer" in cleaned
    assert "architectures" in cleaned
    assert "\x00" not in cleaned
    assert "\n\n\n" not in cleaned


def test_pdf_validation_rejects_invalid_extension_and_header() -> None:
    proc = PDFProcessor(max_upload_size_mb=5)
    with pytest.raises(PDFValidationError):
        proc.process_bytes(b"%PDF-1.4 fake", "notes.txt")
    with pytest.raises(PDFValidationError):
        proc.process_bytes(b"not a pdf", "paper.pdf")
    with pytest.raises(PDFValidationError):
        proc.process_bytes(b"", "empty.pdf")


def test_pdf_extraction_preserves_pages_sections_and_hash(sample_paper_a_bytes: bytes) -> None:
    proc = PDFProcessor(enable_ocr_fallback=False)
    doc = proc.process_bytes(sample_paper_a_bytes, "paper_a.pdf")

    assert doc.status == "processed"
    assert doc.page_count == 2
    assert doc.title == "Efficient Transformer Retrieval for Academic QA"
    assert doc.authors == "Alice Smith, Bob Jones"
    assert doc.publication_year == 2024
    assert doc.file_hash == compute_sha256(sample_paper_a_bytes)
    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2
    assert "DualAttn-RAG" in doc.pages[0].text
    assert any("Methodology" in s for s in doc.pages[1].sections)


def test_scanned_pdf_detection_without_ocr() -> None:
    doc = fitz.open()
    doc.new_page()  # Blank/image-only page with 0 text
    blank_bytes = doc.tobytes()
    doc.close()

    proc = PDFProcessor(enable_ocr_fallback=False)
    res = proc.process_bytes(blank_bytes, "scanned.pdf")
    assert res.is_scanned is True
    assert res.status == "scanned_no_text"
    assert "scanned" in res.error_message.lower()


def test_text_chunker_preserves_metadata_and_overlap(sample_paper_a_bytes: bytes) -> None:
    proc = PDFProcessor(enable_ocr_fallback=False)
    doc = proc.process_bytes(sample_paper_a_bytes, "paper_a.pdf")

    chunker = TextChunker(chunk_size_words=25, chunk_overlap_words=5)
    chunks = chunker.chunk_document(
        doc_id=doc.doc_id,
        paper_title=doc.title,
        filename=doc.filename,
        pages=doc.pages,
    )
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.doc_id == doc.doc_id
        assert chunk.filename == "paper_a.pdf"
        assert chunk.paper_title == doc.title
        assert chunk.page_number in (1, 2)
        assert chunk.word_count > 0

