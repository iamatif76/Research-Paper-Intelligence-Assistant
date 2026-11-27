"""Evidence-based research gap identification distinguishing explicit limitations from inferred gaps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modules.citation_manager import CitationManager, CitationVerificationResult
from modules.database import DatabaseManager
from modules.llm_service import BaseLLMProvider, LLMService
from modules.rag_pipeline import format_evidence_context
from modules.retriever import RetrievedChunk, Retriever
from modules.summarizer import _extract_json_object


@dataclass
class ResearchGapItem:
    """Single documented limitation or AI-inferred research gap."""

    gap_description: str
    category: str
    source_type: str  # "Explicitly Stated by Authors" | "AI-Inferred from Selected Papers"
    supporting_evidence: str
    citations: str
    why_it_matters: str
    future_research_direction: str


@dataclass
class ResearchGapResult:
    """Complete research gap analysis output with verified citations and epistemic disclaimer."""

    papers: list[dict[str, Any]]
    explicit_gaps: list[ResearchGapItem]
    inferred_gaps: list[ResearchGapItem]
    raw_summary: str
    verification: CitationVerificationResult
    disclaimer: str
    evidence_chunks: list[RetrievedChunk] = field(default_factory=list)
    model_used: str = ""
    latency_sec: float = 0.0


class ResearchGapAnalyzer:
    """Analyzes selected research papers to surface explicit limitations and inferred research gaps."""

    DISCLAIMER = (
        "Scope Note: Explicitly stated limitations reflect claims directly made by the authors in the "
        "selected papers. AI-inferred research gaps are synthesized strictly from comparing the selected "
        "uploaded papers and do NOT constitute a claim of novelty across all academic literature."
    )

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

    def _gather_gap_evidence(self, doc_ids: list[str]) -> list[RetrievedChunk]:
        queries = [
            "limitations threats to validity weaknesses drawbacks challenges",
            "future work open problems recommendations extensions",
            "dataset size benchmark generalization failure cases error analysis",
            "experimental results baseline comparison assumptions",
        ]
        seen: set[str] = set()
        collected: list[RetrievedChunk] = []
        for q in queries:
            hits = self.retriever.retrieve_balanced_across_docs(
                q, doc_ids=doc_ids, chunks_per_doc=2, min_score=-1.0
            )
            for h in hits:
                if h.chunk_id not in seen:
                    seen.add(h.chunk_id)
                    collected.append(h)
        collected.sort(key=lambda c: (c.filename, c.page_number, c.chunk_index))
        return collected[:20]

    def _parse_gap_items(
        self,
        raw_items: Any,
        source_type: str,
        evidence: list[RetrievedChunk],
        papers: list[dict[str, Any]],
    ) -> list[ResearchGapItem]:
        if not isinstance(raw_items, list):
            return []
        parsed_items: list[ResearchGapItem] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            desc = str(entry.get("gap_description", "")).strip()
            if not desc:
                continue
            cite_raw = str(entry.get("citations", "")).strip()
            evid_raw = str(entry.get("supporting_evidence", "")).strip()

            # Verify citations in both supporting evidence and citations field
            verif_cite = self.citation_manager.verify_response(
                cite_raw, retrieved_chunks=evidence, documents=papers, strip_invalid=True
            )
            verif_evid = self.citation_manager.verify_response(
                evid_raw, retrieved_chunks=evidence, documents=papers, strip_invalid=True
            )

            parsed_items.append(
                ResearchGapItem(
                    gap_description=desc,
                    category=str(entry.get("category", "General Research Gap")).strip(),
                    source_type=source_type,
                    supporting_evidence=verif_evid.cleaned_text or "See cited pages.",
                    citations=verif_cite.cleaned_text or "No verified citation extracted.",
                    why_it_matters=str(entry.get("why_it_matters", "")).strip(),
                    future_research_direction=str(
                        entry.get("future_research_direction", "")
                    ).strip(),
                )
            )
        return parsed_items

    def analyze_gaps(
        self,
        doc_ids: list[str],
        *,
        provider_override: BaseLLMProvider | None = None,
    ) -> ResearchGapResult:
        """Identify explicit author-stated limitations and AI-inferred gaps with evidence."""
        if not doc_ids:
            raise ValueError("Please select at least 1 paper for research gap analysis.")

        papers: list[dict[str, Any]] = []
        for doc_id in doc_ids:
            doc = self.database.get_document(doc_id)
            if not doc or doc["status"] != "processed":
                raise ValueError(f"Paper '{doc_id}' is not available or not processed.")
            papers.append(doc)

        evidence = self._gather_gap_evidence(doc_ids)
        if not evidence:
            raise ValueError(
                "No indexed chunks found for the selected papers. Reprocess them first."
            )

        context_text = format_evidence_context(evidence)
        system_prompt = (
            "You are a senior academic research methodologist conducting an evidence-based research gap analysis. "
            "Use ONLY the provided document excerpts. "
            "Strictly distinguish between:\n"
            "1. 'explicit_limitations_and_future_work': limitations, weaknesses, or future directions explicitly stated by the authors.\n"
            "2. 'inferred_research_gaps': potential unaddressed problems, missing datasets/evaluation scenarios, conflicting findings, "
            "or experimentation opportunities inferred by analyzing the selected papers together.\n\n"
            "Rules:\n"
            "- NEVER claim a gap is unexplored across all academic literature.\n"
            "- Every item MUST cite real pages from the excerpts using [Paper: <filename>, Page <page_number>].\n"
            "- Never fabricate findings or citations."
        )

        user_prompt = (
            f"Selected Papers ({len(papers)}):\n"
            + "\n".join(f"- {p['title']} ({p['filename']})" for p in papers)
            + f"\n\nRetrieved Evidence:\n{context_text}\n\n"
            "Return a valid JSON object with two arrays:\n"
            '  "explicit_limitations_and_future_work": [...],\n'
            '  "inferred_research_gaps": [...]\n'
            "Each array element must be an object with keys:\n"
            '  "gap_description", "category", "supporting_evidence", "citations", "why_it_matters", "future_research_direction"\n'
            "Categories may be: Unaddressed Research Problem, Methodological Limitation, Missing Dataset / Scenario, "
            "Conflicting Findings, Experimentation Opportunity.\n"
            "Output JSON only."
        )

        resp = self.llm_service.generate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=2200,
            provider_override=provider_override,
        )

        parsed = _extract_json_object(resp.content) or {}
        explicit_gaps = self._parse_gap_items(
            parsed.get("explicit_limitations_and_future_work"),
            "Explicitly Stated by Authors",
            evidence,
            papers,
        )
        inferred_gaps = self._parse_gap_items(
            parsed.get("inferred_research_gaps"),
            "AI-Inferred from Selected Papers",
            evidence,
            papers,
        )

        verification = self.citation_manager.verify_response(
            resp.content,
            retrieved_chunks=evidence,
            documents=papers,
            strip_invalid=True,
        )

        return ResearchGapResult(
            papers=papers,
            explicit_gaps=explicit_gaps,
            inferred_gaps=inferred_gaps,
            raw_summary=verification.cleaned_text,
            verification=verification,
            disclaimer=self.DISCLAIMER,
            evidence_chunks=evidence,
            model_used=resp.model,
            latency_sec=resp.latency_sec,
        )

