"""PDF validation, text extraction (PyMuPDF), metadata parsing, and optional OCR fallback."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

logger = logging.getLogger(__name__)

COMMON_SECTION_PATTERNS = [
    r"abstract",
    r"introduction",
    r"background",
    r"related\s+work",
    r"literature\s+review",
    r"problem\s+statement",
    r"methodology",
    r"methods?",
    r"proposed\s+(?:method|approach|system|framework|architecture)",
    r"system\s+architecture",
    r"materials?\s+and\s+methods?",
    r"experimental\s+setup",
    r"experiments?",
    r"evaluation",
    r"results?(?:\s+and\s+discussion)?",
    r"discussion",
    r"limitations?",
    r"threats?\s+to\s+validity",
    r"conclusions?(?:\s+and\s+future\s+work)?",
    r"future\s+work",
    r"acknowledg(?:e)?ments?",
    r"references?",
    r"appendix",
]

SECTION_LINE_REGEX = re.compile(
    rf"^(?:(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+)?({'|'.join(COMMON_SECTION_PATTERNS)})\s*:?$",
    re.IGNORECASE,
)

NUMBERED_HEADING_REGEX = re.compile(
    r"^(?:\d+(?:\.\d+){0,2}\.?|[IVXLC]+\.)\s+[A-Z][A-Za-z0-9\s,\-:/()]{2,70}$"
)

GENERIC_TITLE_VALUES = {
    "",
    "untitled",
    "document",
    "microsoft word",
    "latex",
    "arxiv",
    "pdf",
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "been", "into", "using", "based", "paper", "study", "approach",
    "method", "results", "model", "models", "data", "system", "research", "analysis",
    "proposed", "performance", "show", "also", "such", "than", "more", "between",
    "which", "their", "these", "used", "can", "will", "not", "but", "all", "one",
    "two", "three", "however", "table", "figure", "section", "et", "al",
}


@dataclass
class ExtractedPage:
    """Represents cleaned text and detected headings from a single PDF page."""

    page_number: int
    text: str
    sections: list[str] = field(default_factory=list)


@dataclass
class ProcessedDocument:
    """Complete result of validating and extracting a research paper PDF."""

    doc_id: str
    filename: str
    title: str
    authors: str
    publication_year: int | None
    page_count: int
    file_hash: str
    file_size_bytes: int
    pages: list[ExtractedPage]
    is_scanned: bool = False
    ocr_used: bool = False
    keywords: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "processed"
    error_message: str = ""


class PDFValidationError(ValueError):
    """Raised when an uploaded file fails PDF validation."""


def compute_sha256(file_bytes: bytes) -> str:
    """Compute SHA-256 hex digest for duplicate document detection."""
    return hashlib.sha256(file_bytes).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-supplied filename to prevent path traversal."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip()
    return cleaned or f"paper_{uuid.uuid4().hex[:8]}.pdf"


def validate_pdf_bytes(
    file_bytes: bytes, filename: str, max_size_mb: int = 50
) -> None:
    """Validate file extension, size, non-emptiness, and PDF magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFValidationError(
            f"Unsupported file type for '{filename}'. Only .pdf files are allowed."
        )
    if not file_bytes:
        raise PDFValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")
    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise PDFValidationError(
            f"File '{filename}' ({size_mb:.2f} MB) exceeds the {max_size_mb} MB limit."
        )
    if not file_bytes.lstrip()[:8].startswith(b"%PDF-"):
        raise PDFValidationError(
            f"File '{filename}' does not have a valid PDF header (%PDF-)."
        )


def clean_extracted_text(raw_text: str) -> str:
    """Clean PDF-extracted text while preserving paragraph boundaries."""
    if not raw_text:
        return ""
    # Remove null bytes and non-printable control characters except newlines/tabs
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words broken by end-of-line hyphenation (e.g., "trans-\nformer")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse multiple spaces/tabs on a line
    text = re.sub(r"[ \t]+", " ", text)
    # Trim whitespace around newlines and collapse 3+ newlines into double newline
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_sections_on_page(
    page: fitz.Page, cleaned_text: str
) -> list[str]:
    """Detect section headings using PyMuPDF font sizes and heading regex patterns."""
    detected: list[str] = []
    seen_lower: set[str] = set()

    def _add_heading(candidate: str) -> None:
        cand = re.sub(r"\s+", " ", candidate).strip(" :.-")
        if len(cand) < 3 or len(cand) > 90:
            return
        low = cand.lower()
        if low not in seen_lower:
            seen_lower.add(low)
            detected.append(cand)

    # Check line patterns in cleaned text
    for line in cleaned_text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) > 85:
            continue
        if SECTION_LINE_REGEX.match(stripped):
            _add_heading(stripped)
        elif NUMBERED_HEADING_REGEX.match(stripped) and not stripped.endswith("."):
            _add_heading(stripped)

    # Inspect font sizes via dict blocks to catch unnumbered bold/large headings
    try:
        block_dict = page.get_text("dict")
        span_sizes: list[float] = []
        line_candidates: list[tuple[str, float, bool]] = []
        for block in block_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in spans).strip()
                if not line_text:
                    continue
                avg_size = sum(s.get("size", 10.0) for s in spans) / len(spans)
                is_bold = any("bold" in (s.get("font", "").lower()) for s in spans)
                span_sizes.append(avg_size)
                line_candidates.append((line_text, avg_size, is_bold))

        if span_sizes:
            sorted_sizes = sorted(span_sizes)
            median_size = sorted_sizes[len(sorted_sizes) // 2]
            for line_text, size, is_bold in line_candidates:
                if (
                    len(line_text) <= 80
                    and (size >= median_size * 1.15 or (is_bold and size >= median_size))
                    and (
                        SECTION_LINE_REGEX.match(line_text)
                        or NUMBERED_HEADING_REGEX.match(line_text)
                    )
                ):
                    _add_heading(line_text)
    except Exception:
        pass

    return detected


def _infer_title_from_first_page(page: fitz.Page, fallback_filename: str) -> str:
    """Infer paper title from the largest text spans on page 1 when metadata lacks it."""
    try:
        block_dict = page.get_text("dict")
        candidates: list[tuple[float, str]] = []
        for block in block_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            block_text_parts = []
            max_size = 0.0
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    t = span.get("text", "").strip()
                    if t:
                        block_text_parts.append(t)
                        max_size = max(max_size, float(span.get("size", 0.0)))
            joined = re.sub(r"\s+", " ", " ".join(block_text_parts)).strip()
            if (
                12 <= len(joined) <= 220
                and not joined.lower().startswith("arxiv:")
                and "http" not in joined.lower()
            ):
                candidates.append((max_size, joined))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            best = candidates[0][1]
            if best.lower() not in GENERIC_TITLE_VALUES:
                return best
    except Exception:
        pass
    return Path(fallback_filename).stem.replace("_", " ").replace("-", " ").strip()


def _extract_publication_year(
    metadata: dict[str, Any], first_page_text: str
) -> int | None:
    """Extract plausible publication year (1980-2030) from PDF metadata or page 1."""
    for key in ("creationDate", "modDate"):
        raw = str(metadata.get(key, "") or "")
        match = re.search(r"(?:D:)?(19[89]\d|20[0-3]\d)", raw)
        if match:
            return int(match.group(1))
    # Check first 1200 chars of page 1 (header/copyright/arXiv date)
    header = first_page_text[:1200]
    years = re.findall(r"\b(19[9]\d|20[0-3]\d)\b", header)
    if years:
        return int(years[0])
    return None


def _extract_keywords(pages: list[ExtractedPage], max_keywords: int = 8) -> list[str]:
    """Extract top domain keywords using simple term frequency after stopword removal."""
    counts: dict[str, int] = {}
    for page in pages[:10]:
        tokens = re.findall(r"\b[a-z][a-z\-]{3,24}\b", page.text.lower())
        for token in tokens:
            if token in STOPWORDS:
                continue
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [word for word, _ in ranked[:max_keywords]]


class PDFProcessor:
    """Handles PDF validation, PyMuPDF extraction, scanned-PDF detection, and optional OCR."""

    def __init__(
        self,
        *,
        max_upload_size_mb: int = 50,
        enable_ocr_fallback: bool = True,
        tesseract_cmd: str = "",
        min_chars_threshold: int = 50,
    ) -> None:
        self.max_upload_size_mb = max_upload_size_mb
        self.enable_ocr_fallback = enable_ocr_fallback
        self.tesseract_cmd = tesseract_cmd
        self.min_chars_threshold = min_chars_threshold

    def is_ocr_available(self) -> tuple[bool, str]:
        """Check whether pytesseract and the Tesseract binary are available."""
        try:
            import pytesseract
            from PIL import Image  # noqa: F401

            if self.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            version = pytesseract.get_tesseract_version()
            return True, f"Tesseract {version}"
        except Exception as exc:
            return False, str(exc)

    def _ocr_page(self, page: fitz.Page) -> str:
        """Render a PDF page to an image and run Tesseract OCR."""
        import pytesseract
        from PIL import Image

        if self.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img)

    def process_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        *,
        doc_id: str | None = None,
    ) -> ProcessedDocument:
        """Validate and extract page-wise text and metadata from PDF bytes."""
        safe_name = sanitize_filename(filename)
        validate_pdf_bytes(file_bytes, safe_name, max_size_mb=self.max_upload_size_mb)

        file_hash = compute_sha256(file_bytes)
        resolved_doc_id = doc_id or uuid.uuid4().hex[:12]

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise PDFValidationError(
                f"Failed to open '{safe_name}' as a valid PDF: {exc}"
            ) from exc

        try:
            if doc.is_encrypted:
                raise PDFValidationError(
                    f"PDF '{safe_name}' is password-protected or encrypted and cannot be read."
                )
            page_count = doc.page_count
            if page_count == 0:
                raise PDFValidationError(f"PDF '{safe_name}' contains 0 pages.")

            raw_metadata = dict(doc.metadata or {})
            pages: list[ExtractedPage] = []
            total_chars = 0

            for idx in range(page_count):
                page = doc.load_page(idx)
                raw_text = page.get_text("text") or ""
                cleaned = clean_extracted_text(raw_text)
                sections = _detect_sections_on_page(page, cleaned)
                total_chars += len(cleaned)
                pages.append(
                    ExtractedPage(
                        page_number=idx + 1,
                        text=cleaned,
                        sections=sections,
                    )
                )

            is_scanned = total_chars < self.min_chars_threshold
            ocr_used = False

            if is_scanned and self.enable_ocr_fallback:
                ocr_ok, ocr_info = self.is_ocr_available()
                if ocr_ok:
                    logger.info(
                        "Scanned PDF detected for '%s'; running OCR via %s",
                        safe_name,
                        ocr_info,
                    )
                    ocr_pages: list[ExtractedPage] = []
                    ocr_chars = 0
                    for idx in range(page_count):
                        page = doc.load_page(idx)
                        ocr_raw = self._ocr_page(page)
                        ocr_cleaned = clean_extracted_text(ocr_raw)
                        sections = _detect_sections_on_page(page, ocr_cleaned)
                        ocr_chars += len(ocr_cleaned)
                        ocr_pages.append(
                            ExtractedPage(
                                page_number=idx + 1,
                                text=ocr_cleaned,
                                sections=sections,
                            )
                        )
                    if ocr_chars >= self.min_chars_threshold:
                        pages = ocr_pages
                        total_chars = ocr_chars
                        ocr_used = True
                else:
                    logger.warning(
                        "Scanned PDF '%s' has no extractable text and Tesseract OCR is unavailable (%s).",
                        safe_name,
                        ocr_info,
                    )

            meta_title = str(raw_metadata.get("title", "") or "").strip()
            if meta_title.lower() in GENERIC_TITLE_VALUES or len(meta_title) < 4:
                title = _infer_title_from_first_page(doc.load_page(0), safe_name)
            else:
                title = meta_title

            authors = str(raw_metadata.get("author", "") or "").strip()
            first_page_text = pages[0].text if pages else ""
            publication_year = _extract_publication_year(raw_metadata, first_page_text)
            keywords = _extract_keywords(pages)

            if total_chars < self.min_chars_threshold:
                status = "scanned_no_text"
                error_message = (
                    "This PDF appears to be scanned or image-based with no extractable text. "
                    "Enable Tesseract OCR or upload a text-selectable PDF."
                )
            else:
                status = "processed"
                error_message = ""

            return ProcessedDocument(
                doc_id=resolved_doc_id,
                filename=safe_name,
                title=title,
                authors=authors,
                publication_year=publication_year,
                page_count=page_count,
                file_hash=file_hash,
                file_size_bytes=len(file_bytes),
                pages=pages,
                is_scanned=is_scanned,
                ocr_used=ocr_used,
                keywords=keywords,
                metadata={
                    k: str(v)
                    for k, v in raw_metadata.items()
                    if v is not None and str(v).strip()
                },
                status=status,
                error_message=error_message,
            )
        finally:
            doc.close()

    def process_file(self, file_path: Path | str) -> ProcessedDocument:
        """Read a PDF file from disk and extract its pages and metadata."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        return self.process_bytes(path.read_bytes(), path.name)

