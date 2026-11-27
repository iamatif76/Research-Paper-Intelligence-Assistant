"""Page-aware text chunking that preserves paper title, filename, page number, and section heading."""

from __future__ import annotations

import re
from dataclasses import dataclass

from modules.pdf_processor import ExtractedPage


@dataclass
class TextChunk:
    """A retrievable unit of text tied to an exact document page and section."""

    chunk_id: str
    doc_id: str
    paper_title: str
    filename: str
    page_number: int
    section_heading: str
    chunk_index: int
    text: str
    word_count: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "paper_title": self.paper_title,
            "filename": self.filename,
            "page_number": self.page_number,
            "section_heading": self.section_heading,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "word_count": self.word_count,
        }


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences/paragraphs without breaking abbreviations excessively."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", para)
        for sent in sentences:
            cleaned = sent.strip()
            if cleaned:
                units.append(cleaned)
    return units


class TextChunker:
    """Splits page-wise extracted text into overlapping chunks while preserving provenance."""

    def __init__(
        self, chunk_size_words: int = 220, chunk_overlap_words: int = 45
    ) -> None:
        if chunk_size_words < 20:
            raise ValueError("chunk_size_words must be at least 20")
        if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
            raise ValueError(
                "chunk_overlap_words must be >= 0 and < chunk_size_words"
            )
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words

    def chunk_document(
        self,
        *,
        doc_id: str,
        paper_title: str,
        filename: str,
        pages: list[ExtractedPage],
    ) -> list[TextChunk]:
        """Chunk all pages of a document while preserving exact page numbers and section context."""
        all_chunks: list[TextChunk] = []
        active_section = "Front Matter / Title"
        chunk_counter = 0

        for page in pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            known_headings = {s.lower(): s for s in page.sections}
            units = _split_into_sentences(page_text)
            if not units:
                continue

            current_words: list[str] = []
            current_section = active_section

            for unit in units:
                first_line = unit.splitlines()[0].strip(" :.-").lower()
                if first_line in known_headings:
                    active_section = known_headings[first_line]
                    if not current_words:
                        current_section = active_section
                elif page.sections:
                    # Update active section if a known heading starts the unit
                    for low_h, orig_h in known_headings.items():
                        if unit.lower().startswith(low_h):
                            active_section = orig_h
                            if not current_words:
                                current_section = active_section
                            break

                unit_words = unit.split()

                # Handle an abnormally long single sentence/block by slicing by words
                if len(unit_words) > self.chunk_size_words:
                    if current_words:
                        chunk_counter += 1
                        all_chunks.append(
                            TextChunk(
                                chunk_id=f"{doc_id}_p{page.page_number}_c{chunk_counter}",
                                doc_id=doc_id,
                                paper_title=paper_title,
                                filename=filename,
                                page_number=page.page_number,
                                section_heading=current_section,
                                chunk_index=chunk_counter,
                                text=" ".join(current_words),
                                word_count=len(current_words),
                            )
                        )
                        current_words = []

                    step = max(1, self.chunk_size_words - self.chunk_overlap_words)
                    for start in range(0, len(unit_words), step):
                        window = unit_words[start : start + self.chunk_size_words]
                        if not window:
                            continue
                        chunk_counter += 1
                        all_chunks.append(
                            TextChunk(
                                chunk_id=f"{doc_id}_p{page.page_number}_c{chunk_counter}",
                                doc_id=doc_id,
                                paper_title=paper_title,
                                filename=filename,
                                page_number=page.page_number,
                                section_heading=active_section,
                                chunk_index=chunk_counter,
                                text=" ".join(window),
                                word_count=len(window),
                            )
                        )
                    current_section = active_section
                    continue

                if len(current_words) + len(unit_words) > self.chunk_size_words and current_words:
                    chunk_counter += 1
                    all_chunks.append(
                        TextChunk(
                            chunk_id=f"{doc_id}_p{page.page_number}_c{chunk_counter}",
                            doc_id=doc_id,
                            paper_title=paper_title,
                            filename=filename,
                            page_number=page.page_number,
                            section_heading=current_section,
                            chunk_index=chunk_counter,
                            text=" ".join(current_words),
                            word_count=len(current_words),
                        )
                    )
                    if self.chunk_overlap_words > 0:
                        current_words = current_words[-self.chunk_overlap_words :]
                    else:
                        current_words = []
                    current_section = active_section

                current_words.extend(unit_words)

            if current_words:
                chunk_counter += 1
                all_chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_p{page.page_number}_c{chunk_counter}",
                        doc_id=doc_id,
                        paper_title=paper_title,
                        filename=filename,
                        page_number=page.page_number,
                        section_heading=current_section,
                        chunk_index=chunk_counter,
                        text=" ".join(current_words),
                        word_count=len(current_words),
                    )
                )

            # Propagate last heading detected on this page if no inline match updated it
            if page.sections:
                active_section = page.sections[-1]

        return all_chunks

