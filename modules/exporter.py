"""Export utilities for summaries, comparison tables, research gaps, and Q&A history (PDF, TXT, CSV)."""

from __future__ import annotations

import csv
import io
from typing import Any

import pymupdf as fitz  # PyMuPDF
import pandas as pd

from modules.paper_comparator import PaperComparisonResult
from modules.research_gap_analyzer import ResearchGapResult
from modules.summarizer import SUMMARY_FIELDS, PaperSummaryResult


def text_to_pdf_bytes(title: str, body_sections: list[tuple[str, str]]) -> bytes:
    """Render clean multi-page PDF output using PyMuPDF Story HTML layout."""
    html_parts = [
        "<html><head><style>",
        "body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1e293b; }",
        "h1 { font-size: 16pt; color: #0f172a; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 6px; }",
        "h2 { font-size: 12pt; color: #1e3a8a; margin-top: 14px; margin-bottom: 4px; }",
        "p { margin-top: 2px; margin-bottom: 8px; white-space: pre-wrap; }",
        ".meta { font-size: 9pt; color: #475569; margin-bottom: 12px; }",
        "</style></head><body>",
        f"<h1>{_escape_html(title)}</h1>",
    ]
    for heading, content in body_sections:
        html_parts.append(f"<h2>{_escape_html(heading)}</h2>")
        html_parts.append(f"<p>{_escape_html(content)}</p>")
    html_parts.append("</body></html>")
    html = "".join(html_parts)

    story = fitz.Story(html=html)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (45, 45, -45, -45)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def export_summary_txt(result: PaperSummaryResult) -> str:
    lines = [
        f"RESEARCH PAPER SUMMARY ({result.style})",
        "=" * 72,
        f"Title:    {result.paper_title}",
        f"Filename: {result.filename}",
        f"Model:    {result.model_used or 'N/A'}",
        f"Verified Citations: {len(result.verification.verified_citations)}",
        "",
    ]
    for key, label in SUMMARY_FIELDS:
        lines.append(f"## {label}")
        lines.append(result.sections.get(key, "Not reported."))
        lines.append("")
    return "\n".join(lines)


def export_summary_pdf(result: PaperSummaryResult) -> bytes:
    sections: list[tuple[str, str]] = [
        (
            "Document Info",
            f"Paper Title: {result.paper_title}\nFilename: {result.filename}\n"
            f"Summary Style: {result.style}\nModel: {result.model_used or 'N/A'}\n"
            f"Verified Citations: {len(result.verification.verified_citations)}",
        )
    ]
    for key, label in SUMMARY_FIELDS:
        sections.append((label, result.sections.get(key, "Not reported.")))
    return text_to_pdf_bytes(f"Paper Summary: {result.paper_title}", sections)


def export_comparison_csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False)


def export_comparison_txt(result: PaperComparisonResult) -> str:
    lines = [
        "MULTI-PAPER COMPARISON REPORT",
        "=" * 72,
        "Compared Papers:",
    ]
    for p in result.papers:
        lines.append(f"- {p['title']} ({p['filename']})")
    lines.append("")
    lines.append("## Comparison Table")
    lines.append(result.comparison_df.to_string(index=False))
    lines.append("")
    lines.append("## Comparative Synthesis")
    lines.append(result.narrative_summary)
    return "\n".join(lines)


def export_gaps_txt(result: ResearchGapResult) -> str:
    lines = [
        "EVIDENCE-BASED RESEARCH GAP ANALYSIS",
        "=" * 72,
        result.disclaimer,
        "",
        "Analyzed Papers:",
    ]
    for p in result.papers:
        lines.append(f"- {p['title']} ({p['filename']})")
    lines.append("")
    lines.append("1. EXPLICIT LIMITATIONS & FUTURE WORK STATED BY AUTHORS")
    lines.append("-" * 60)
    for i, g in enumerate(result.explicit_gaps, start=1):
        lines.extend(
            [
                f"[{i}] ({g.category}) {g.gap_description}",
                f"    Evidence:  {g.supporting_evidence}",
                f"    Citations: {g.citations}",
                f"    Why it matters: {g.why_it_matters}",
                f"    Future direction: {g.future_research_direction}",
                "",
            ]
        )
    if not result.explicit_gaps:
        lines.append("None extracted.\n")

    lines.append("2. AI-INFERRED RESEARCH GAPS FROM SELECTED PAPERS")
    lines.append("-" * 60)
    for i, g in enumerate(result.inferred_gaps, start=1):
        lines.extend(
            [
                f"[{i}] ({g.category}) {g.gap_description}",
                f"    Evidence:  {g.supporting_evidence}",
                f"    Citations: {g.citations}",
                f"    Why it matters: {g.why_it_matters}",
                f"    Future direction: {g.future_research_direction}",
                "",
            ]
        )
    if not result.inferred_gaps:
        lines.append("None extracted.\n")

    return "\n".join(lines)


def export_gaps_pdf(result: ResearchGapResult) -> bytes:
    sections: list[tuple[str, str]] = [
        ("Scope & Methodology Note", result.disclaimer),
        (
            "Analyzed Papers",
            "\n".join(f"- {p['title']} ({p['filename']})" for p in result.papers),
        ),
    ]
    explicit_text = "\n\n".join(
        f"{i}. [{g.category}] {g.gap_description}\n"
        f"Supporting Evidence: {g.supporting_evidence}\n"
        f"Citations: {g.citations}\n"
        f"Why It Matters: {g.why_it_matters}\n"
        f"Future Research Direction: {g.future_research_direction}"
        for i, g in enumerate(result.explicit_gaps, start=1)
    ) or "No explicit limitations extracted."
    sections.append(
        ("1. Explicitly Stated Limitations & Future Work", explicit_text)
    )

    inferred_text = "\n\n".join(
        f"{i}. [{g.category}] {g.gap_description}\n"
        f"Supporting Evidence: {g.supporting_evidence}\n"
        f"Citations: {g.citations}\n"
        f"Why It Matters: {g.why_it_matters}\n"
        f"Future Research Direction: {g.future_research_direction}"
        for i, g in enumerate(result.inferred_gaps, start=1)
    ) or "No inferred research gaps extracted."
    sections.append(
        ("2. AI-Inferred Potential Research Gaps (Selected Papers Only)", inferred_text)
    )
    return text_to_pdf_bytes("Evidence-Based Research Gap Analysis", sections)


def export_chat_history_txt(session: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    lines = [
        f"Q&A RESEARCH SESSION: {session.get('title', 'Untitled')}",
        f"Created: {session.get('created_at', '')}",
        "=" * 72,
        "",
    ]
    for msg in messages:
        role = msg["role"].upper()
        lines.append(f"[{role}] ({msg.get('created_at', '')})")
        lines.append(msg["content"])
        if msg.get("citations"):
            lines.append("Verified Citations:")
            for c in msg["citations"]:
                lines.append(
                    f"  - {c.get('filename', c.get('cited_paper'))}, Page {c.get('page_number')} "
                    f"[{c.get('status', 'verified')}]"
                )
        lines.append("")
    return "\n".join(lines)


def export_chat_history_csv(messages: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["role", "content", "verified_citations", "response_time_sec", "created_at"]
    )
    for msg in messages:
        cites = "; ".join(
            f"{c.get('filename', c.get('cited_paper'))} p.{c.get('page_number')}"
            for c in msg.get("citations", [])
        )
        writer.writerow(
            [
                msg.get("role", ""),
                msg.get("content", ""),
                cites,
                msg.get("response_time_sec", ""),
                msg.get("created_at", ""),
            ]
        )
    return buf.getvalue()

