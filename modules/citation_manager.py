"""Source citation parsing and strict evidence verification against real uploaded documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from modules.retriever import RetrievedChunk


# Matches formats like:
# [Paper: Research_Paper_A.pdf, Page 5]
# [Paper: Research_Paper_A.pdf, Page 5, Section: Methodology]
# [Research_Paper_A.pdf, Page 5]
CITATION_PATTERN = re.compile(
    r"\[(?:Paper:\s*)?([^,\[\]]+?),\s*Pages?\s*(\d+)(?:\s*[-–]\s*(\d+))?"
    r"(?:,\s*Section:\s*([^\[\]]+?))?\]",
    re.IGNORECASE,
)


@dataclass
class CitationRecord:
    """Structured citation extracted from generated output and verified against documents."""

    raw_text: str
    cited_paper: str
    page_number: int
    section_heading: str
    status: str  # "verified" | "valid_page_not_in_retrieval" | "invalid"
    doc_id: str | None = None
    filename: str | None = None
    paper_title: str | None = None
    reason: str = ""
    evidence_excerpts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "cited_paper": self.cited_paper,
            "page_number": self.page_number,
            "section_heading": self.section_heading,
            "status": self.status,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "paper_title": self.paper_title,
            "reason": self.reason,
            "evidence_excerpts": self.evidence_excerpts,
        }


@dataclass
class CitationVerificationResult:
    """Result of verifying all citations inside an AI-generated answer."""

    cleaned_text: str
    verified_citations: list[CitationRecord]
    unretrieved_citations: list[CitationRecord]
    invalid_citations: list[CitationRecord]
    total_citations_found: int
    citation_accuracy: float | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_citations_found": self.total_citations_found,
            "verified_count": len(self.verified_citations),
            "unretrieved_count": len(self.unretrieved_citations),
            "invalid_count": len(self.invalid_citations),
            "citation_accuracy": self.citation_accuracy,
        }


class CitationManager:
    """Parses and verifies citations against actual document metadata and retrieved chunks."""

    @staticmethod
    def format_citation(
        filename: str, page_number: int, section_heading: str = ""
    ) -> str:
        if section_heading and section_heading.strip():
            return f"[Paper: {filename}, Page {page_number}, Section: {section_heading.strip()}]"
        return f"[Paper: {filename}, Page {page_number}]"

    @staticmethod
    def _match_document(
        cited_paper: str, documents: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        target = cited_paper.strip().strip("\"'").lower()
        if not target:
            return None
        for doc in documents:
            fname = str(doc.get("filename", "")).lower()
            title = str(doc.get("title", "")).lower()
            if target == fname or target == title:
                return doc
        # Partial safe match if filename stem or unique title substring matches
        for doc in documents:
            fname = str(doc.get("filename", "")).lower()
            stem = fname[:-4] if fname.endswith(".pdf") else fname
            title = str(doc.get("title", "")).lower()
            if target == stem or (len(target) >= 8 and (target in fname or target in title)):
                return doc
        return None

    def verify_response(
        self,
        response_text: str,
        *,
        retrieved_chunks: list[RetrievedChunk],
        documents: list[dict[str, Any]],
        strip_invalid: bool = True,
    ) -> CitationVerificationResult:
        """Verify every citation in response_text against real documents and retrieved chunks."""
        verified: list[CitationRecord] = []
        unretrieved: list[CitationRecord] = []
        invalid: list[CitationRecord] = []

        # Index retrieved chunks by (doc_id, page_number)
        retrieved_map: dict[tuple[str, int], list[RetrievedChunk]] = {}
        for chunk in retrieved_chunks:
            retrieved_map.setdefault((chunk.doc_id, chunk.page_number), []).append(chunk)

        cleaned_text = response_text
        replacements: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str, int]] = set()

        for match in CITATION_PATTERN.finditer(response_text):
            raw_cite = match.group(0)
            paper_str = match.group(1).strip()
            start_page = int(match.group(2))
            end_page = int(match.group(3)) if match.group(3) else start_page
            section_str = (match.group(4) or "").strip()

            doc = self._match_document(paper_str, documents)
            if not doc:
                rec = CitationRecord(
                    raw_text=raw_cite,
                    cited_paper=paper_str,
                    page_number=start_page,
                    section_heading=section_str,
                    status="invalid",
                    reason="Cited document does not match any uploaded paper.",
                )
                invalid.append(rec)
                if strip_invalid:
                    replacements.append(
                        (raw_cite, f"[Unverified Citation Removed: {paper_str}, Page {start_page}]")
                    )
                continue

            page_count = int(doc.get("page_count", 0))
            pages_to_check = list(range(start_page, min(end_page, start_page + 5) + 1))

            for pg in pages_to_check:
                dedup_key = (raw_cite, doc["doc_id"], pg)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                if pg < 1 or pg > page_count:
                    rec = CitationRecord(
                        raw_text=raw_cite,
                        cited_paper=paper_str,
                        page_number=pg,
                        section_heading=section_str,
                        status="invalid",
                        doc_id=doc["doc_id"],
                        filename=doc["filename"],
                        paper_title=doc["title"],
                        reason=f"Page {pg} is out of range (paper has {page_count} pages).",
                    )
                    invalid.append(rec)
                    if strip_invalid:
                        replacements.append(
                            (
                                raw_cite,
                                f"[Invalid Page Citation Removed: {doc['filename']}, Page {pg}]",
                            )
                        )
                    continue

                matching_chunks = retrieved_map.get((doc["doc_id"], pg), [])
                if matching_chunks:
                    best_section = section_str or matching_chunks[0].section_heading
                    excerpts = [
                        {
                            "chunk_id": c.chunk_id,
                            "section_heading": c.section_heading,
                            "score": c.score,
                            "text": c.text,
                        }
                        for c in matching_chunks
                    ]
                    verified.append(
                        CitationRecord(
                            raw_text=raw_cite,
                            cited_paper=paper_str,
                            page_number=pg,
                            section_heading=best_section,
                            status="verified",
                            doc_id=doc["doc_id"],
                            filename=doc["filename"],
                            paper_title=doc["title"],
                            reason="Verified against uploaded document and retrieved evidence.",
                            evidence_excerpts=excerpts,
                        )
                    )
                else:
                    unretrieved.append(
                        CitationRecord(
                            raw_text=raw_cite,
                            cited_paper=paper_str,
                            page_number=pg,
                            section_heading=section_str,
                            status="valid_page_not_in_retrieval",
                            doc_id=doc["doc_id"],
                            filename=doc["filename"],
                            paper_title=doc["title"],
                            reason="Document and page exist, but this page was not in the retrieved evidence set.",
                        )
                    )
                    if strip_invalid:
                        replacements.append(
                            (
                                raw_cite,
                                f"[Unretrieved Page Flagged: {doc['filename']}, Page {pg}]",
                            )
                        )

        for old, new in replacements:
            cleaned_text = cleaned_text.replace(old, new)

        total = len(verified) + len(unretrieved) + len(invalid)
        accuracy = round(len(verified) / total, 4) if total > 0 else None

        return CitationVerificationResult(
            cleaned_text=cleaned_text,
            verified_citations=verified,
            unretrieved_citations=unretrieved,
            invalid_citations=invalid,
            total_citations_found=total,
            citation_accuracy=accuracy,
        )

