"""Tests for citation parsing and strict verification against uploaded papers & pages."""

from __future__ import annotations

from modules.citation_manager import CitationManager
from modules.retriever import RetrievedChunk


def test_citation_verification_valid_unretrieved_and_invalid() -> None:
    cm = CitationManager()
    docs = [
        {
            "doc_id": "d1",
            "filename": "paper_a.pdf",
            "title": "Transformer QA",
            "page_count": 5,
        }
    ]
    retrieved = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            paper_title="Transformer QA",
            filename="paper_a.pdf",
            page_number=2,
            section_heading="Methodology",
            chunk_index=1,
            text="DualAttn-RAG uses SciQA-50k.",
            score=0.91,
        )
    ]

    llm_output = (
        "DualAttn-RAG trains on SciQA-50k [Paper: paper_a.pdf, Page 2, Section: Methodology]. "
        "It also mentions another note [Paper: paper_a.pdf, Page 4]. "
        "Fake claim [Paper: nonexistent.pdf, Page 1] and bad page [Paper: paper_a.pdf, Page 99]."
    )

    res = cm.verify_response(
        llm_output, retrieved_chunks=retrieved, documents=docs, strip_invalid=True
    )
    assert len(res.verified_citations) == 1
    assert res.verified_citations[0].page_number == 2
    assert len(res.unretrieved_citations) == 1
    assert res.unretrieved_citations[0].page_number == 4
    assert len(res.invalid_citations) == 2
    assert "[Unverified Citation Removed: nonexistent.pdf, Page 1]" in res.cleaned_text
    assert "[Invalid Page Citation Removed: paper_a.pdf, Page 99]" in res.cleaned_text
    assert res.citation_accuracy == 0.25

