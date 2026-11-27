"""Dedicated research paper summarization module with style options and verified citations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from modules.citation_manager import CitationManager, CitationVerificationResult
from modules.database import DatabaseManager
from modules.llm_service import BaseLLMProvider, LLMService
from modules.rag_pipeline import format_evidence_context
from modules.retriever import RetrievedChunk, Retriever


SUMMARY_STYLES = {
    "Short summary": (
        "Provide a concise, high-level executive summary (2-4 sentences per field). "
        "Highlight only the core points with exact page citations."
    ),
    "Detailed summary": (
        "Provide a thorough, comprehensive academic summary (4-7 sentences per field where available). "
        "Include specific parameters, experimental settings, and cited evidence."
    ),
    "Technical summary": (
        "Provide a technical summary aimed at ML/CS researchers. Emphasize mathematical formulations, "
        "algorithms, architectures, hyperparameters, datasets, metrics, and quantitative results with citations."
    ),
    "Beginner-friendly explanation": (
        "Explain the paper clearly for an undergraduate student or newcomer to the field. "
        "Define technical terms in plain language while staying strictly faithful to the paper and citing pages."
    ),
}

SUMMARY_FIELDS = [
    ("abstract_summary", "Abstract Summary"),
    ("research_problem", "Research Problem"),
    ("objectives", "Objectives"),
    ("main_contributions", "Main Contributions"),
    ("methodology", "Methodology"),
    ("dataset", "Dataset"),
    ("experimental_results", "Experimental Results"),
    ("limitations", "Limitations"),
    ("future_work", "Future Work"),
]


@dataclass
class PaperSummaryResult:
    """Structured paper summary with verified citations and style metadata."""

    doc_id: str
    filename: str
    paper_title: str
    style: str
    sections: dict[str, str]
    verification: CitationVerificationResult
    model_used: str = ""
    latency_sec: float = 0.0
    evidence_chunks: list[RetrievedChunk] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "paper_title": self.paper_title,
            "style": self.style,
            "sections": self.sections,
            "verification": self.verification.to_summary_dict(),
            "verified_citations": [c.to_dict() for c in self.verification.verified_citations],
            "model_used": self.model_used,
            "latency_sec": self.latency_sec,
        }


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from LLM output, handling markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class PaperSummarizer:
    """Generates structured, citation-backed summaries for uploaded research papers."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        llm_service: LLMService,
        citation_manager: CitationManager,
        database: DatabaseManager,
    ) -> None:
        self.retriever = retriever
        self.llm_service = llm_service
        self.citation_manager = citation_manager
        self.database = database

    def _gather_paper_evidence(self, doc: dict[str, Any]) -> list[RetrievedChunk]:
        """Collect representative chunks spanning abstract, methods, results, and limitations."""
        doc_id = doc["doc_id"]
        topic_queries = [
            "abstract introduction research problem objectives main contributions",
            "methodology proposed approach architecture algorithm model",
            "dataset experimental setup evaluation metrics experimental results",
            "limitations discussion threats to validity conclusion future work",
        ]
        seen_ids: set[str] = set()
        collected: list[RetrievedChunk] = []

        for query in topic_queries:
            hits = self.retriever.retrieve(
                query, top_k=3, doc_ids=[doc_id], min_score=-1.0
            )
            for hit in hits:
                if hit.chunk_id not in seen_ids:
                    seen_ids.add(hit.chunk_id)
                    collected.append(hit)

        # Ensure page 1 and final page chunks are included if vector store had them
        all_doc_chunks = self.retriever.vector_store.get_document_chunks(doc_id)
        if all_doc_chunks:
            edge_chunks = all_doc_chunks[:2] + all_doc_chunks[-2:]
            for raw in edge_chunks:
                if raw["chunk_id"] not in seen_ids:
                    seen_ids.add(raw["chunk_id"])
                    collected.append(
                        RetrievedChunk.from_dict({**raw, "score": 0.5})
                    )

        collected.sort(key=lambda c: (c.page_number, c.chunk_index))
        return collected[:14]

    def summarize_paper(
        self,
        doc_id: str,
        *,
        style: str = "Detailed summary",
        provider_override: BaseLLMProvider | None = None,
        save_to_db: bool = True,
    ) -> PaperSummaryResult:
        """Generate a 9-part structured summary with verified page citations."""
        doc = self.database.get_document(doc_id)
        if not doc:
            raise ValueError(f"Document '{doc_id}' not found in Research Library.")
        if doc["status"] != "processed":
            raise ValueError(
                f"Document '{doc['filename']}' is not in 'processed' state (status: {doc['status']})."
            )

        if style not in SUMMARY_STYLES:
            style = "Detailed summary"

        evidence = self._gather_paper_evidence(doc)
        if not evidence:
            raise ValueError(
                f"No indexed text chunks found for '{doc['filename']}'. Try reprocessing the document."
            )

        context_text = format_evidence_context(evidence)
        style_instruction = SUMMARY_STYLES[style]
        field_keys = ", ".join(k for k, _ in SUMMARY_FIELDS)

        system_prompt = (
            "You are an academic research paper analyst. "
            "Summarize the research paper ONLY from the provided excerpts. "
            "NEVER fabricate findings, datasets, metrics, or page numbers. "
            "If a section (such as limitations or future work) is not mentioned in the excerpts, "
            'write "Not reported in the retrieved sections of the paper." '
            "Include inline citations in the exact format [Paper: <filename>, Page <page_number>] "
            "for factual claims.\n"
            f"Style instruction: {style_instruction}"
        )

        user_prompt = (
            f"Paper Filename: {doc['filename']}\n"
            f"Paper Title: {doc['title']}\n\n"
            f"Retrieved Excerpts:\n{context_text}\n\n"
            "Return a valid JSON object with EXACTLY these keys:\n"
            f"{field_keys}\n\n"
            "Each value must be a well-written string with inline citations [Paper: "
            f"{doc['filename']}, Page X]. Output JSON only."
        )

        llm_resp = self.llm_service.generate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=2200,
            provider_override=provider_override,
        )

        parsed = _extract_json_object(llm_resp.content)
        raw_sections: dict[str, str] = {}
        if parsed:
            for key, _ in SUMMARY_FIELDS:
                val = parsed.get(key)
                if isinstance(val, list):
                    raw_sections[key] = "\n".join(f"- {item}" for item in val)
                elif val is not None and str(val).strip():
                    raw_sections[key] = str(val).strip()
                else:
                    raw_sections[key] = "Not reported in the retrieved sections of the paper."
        else:
            # Graceful fallback if a small local model returns plain markdown instead of JSON
            raw_sections = {key: "" for key, _ in SUMMARY_FIELDS}
            raw_sections["abstract_summary"] = llm_resp.content
            for key, label in SUMMARY_FIELDS[1:]:
                pattern = re.compile(
                    rf"(?:#+\s*|\*\*)?{re.escape(label)}(?:\*\*)?\s*:?\s*(.*?)(?=\n(?:#+\s*|\*\*[A-Z])|\Z)",
                    re.IGNORECASE | re.DOTALL,
                )
                m = pattern.search(llm_resp.content)
                raw_sections[key] = (
                    m.group(1).strip()
                    if m and m.group(1).strip()
                    else "Not reported in the retrieved sections of the paper."
                )

        # Verify citations across all generated sections
        combined_text = "\n\n".join(
            f"### {label}\n{raw_sections[key]}" for key, label in SUMMARY_FIELDS
        )
        verification = self.citation_manager.verify_response(
            combined_text,
            retrieved_chunks=evidence,
            documents=[doc],
            strip_invalid=True,
        )

        # Apply citation verification per section as well
        verified_sections: dict[str, str] = {}
        for key, _ in SUMMARY_FIELDS:
            sec_verif = self.citation_manager.verify_response(
                raw_sections[key],
                retrieved_chunks=evidence,
                documents=[doc],
                strip_invalid=True,
            )
            verified_sections[key] = sec_verif.cleaned_text

        if save_to_db:
            self.database.save_summary(
                doc_id=doc_id,
                style=style,
                summary=verified_sections,
                citations=[c.to_dict() for c in verification.verified_citations],
            )

        return PaperSummaryResult(
            doc_id=doc_id,
            filename=doc["filename"],
            paper_title=doc["title"],
            style=style,
            sections=verified_sections,
            verification=verification,
            model_used=llm_resp.model,
            latency_sec=llm_resp.latency_sec,
            evidence_chunks=evidence,
        )

