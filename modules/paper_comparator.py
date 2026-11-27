"""Multi-paper structured comparison module with citation verification and metric extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from modules.citation_manager import CitationManager, CitationVerificationResult
from modules.database import DatabaseManager
from modules.llm_service import BaseLLMProvider, LLMService
from modules.rag_pipeline import format_evidence_context
from modules.retriever import RetrievedChunk, Retriever
from modules.summarizer import _extract_json_object


COMPARISON_PARAMETERS = [
    ("research_problem", "Research problem"),
    ("objectives", "Objectives"),
    ("methodology", "Methodology"),
    ("algorithms_or_models", "Algorithms or models"),
    ("dataset", "Dataset"),
    ("evaluation_metrics", "Evaluation metrics"),
    ("experimental_results", "Experimental results"),
    ("limitations", "Limitations"),
    ("future_work", "Future work"),
]


@dataclass
class PaperComparisonResult:
    """Structured multi-paper comparison table, narrative, and verified citations."""

    papers: list[dict[str, Any]]
    comparison_df: pd.DataFrame
    narrative_summary: str
    verification: CitationVerificationResult
    reported_metrics: list[dict[str, Any]] = field(default_factory=list)
    evidence_chunks: list[RetrievedChunk] = field(default_factory=list)
    model_used: str = ""
    latency_sec: float = 0.0


class PaperComparator:
    """Extracts comparable parameters across 2+ papers and synthesizes evidence-backed comparisons."""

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

    def _gather_paper_chunks(self, doc_id: str) -> list[RetrievedChunk]:
        queries = [
            "research problem objective motivation contribution",
            "methodology architecture algorithm model proposed",
            "dataset benchmark training test split evaluation metrics",
            "experimental results accuracy F1 score baseline comparison",
            "limitations future work conclusion",
        ]
        seen: set[str] = set()
        chunks: list[RetrievedChunk] = []
        for q in queries:
            hits = self.retriever.retrieve(q, top_k=2, doc_ids=[doc_id], min_score=-1.0)
            for h in hits:
                if h.chunk_id not in seen:
                    seen.add(h.chunk_id)
                    chunks.append(h)
        chunks.sort(key=lambda c: (c.page_number, c.chunk_index))
        return chunks[:10]

    def _extract_single_paper_matrix(
        self,
        doc: dict[str, Any],
        chunks: list[RetrievedChunk],
        provider_override: BaseLLMProvider | None = None,
    ) -> tuple[dict[str, str], list[dict[str, Any]], str, float]:
        context_text = format_evidence_context(chunks)
        param_keys = ", ".join(k for k, _ in COMPARISON_PARAMETERS)
        system_prompt = (
            "You are an expert academic reviewer extracting structured comparison attributes from a single paper. "
            "Use ONLY the provided excerpts. "
            'If a parameter is not mentioned, return EXACTLY "Not reported in the paper". '
            "Never invent datasets, metrics, or results. "
            f"Include inline citations [Paper: {doc['filename']}, Page X] whenever information is extracted."
        )
        user_prompt = (
            f"Paper: {doc['title']} ({doc['filename']})\n\n"
            f"Excerpts:\n{context_text}\n\n"
            "Return a valid JSON object with:\n"
            f"1. Keys: {param_keys} (each a concise string with [Paper: {doc['filename']}, Page X] citations, "
            'or "Not reported in the paper").\n'
            '2. Key "numeric_metrics": a list of objects {"metric": str, "value": float, "unit_or_scale": str, "page": int} '
            "ONLY for explicitly reported quantitative scores (e.g., Accuracy 92.4, F1 0.89). "
            "If none are clearly numeric, return []. Output JSON only."
        )
        resp = self.llm_service.generate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1600,
            provider_override=provider_override,
        )
        parsed = _extract_json_object(resp.content) or {}
        row_values: dict[str, str] = {}
        for key, _ in COMPARISON_PARAMETERS:
            val = parsed.get(key)
            text_val = (
                "\n".join(str(x) for x in val)
                if isinstance(val, list)
                else str(val or "").strip()
            )
            if not text_val:
                text_val = "Not reported in the paper"
            verif = self.citation_manager.verify_response(
                text_val,
                retrieved_chunks=chunks,
                documents=[doc],
                strip_invalid=True,
            )
            row_values[key] = verif.cleaned_text

        metrics: list[dict[str, Any]] = []
        raw_metrics = parsed.get("numeric_metrics")
        if isinstance(raw_metrics, list):
            for item in raw_metrics:
                if not isinstance(item, dict):
                    continue
                try:
                    val_num = float(item["value"])
                    metric_name = str(item.get("metric", "")).strip()
                    page_num = int(item.get("page", 1))
                    if metric_name and 1 <= page_num <= int(doc["page_count"]):
                        metrics.append(
                            {
                                "paper_title": doc["title"],
                                "filename": doc["filename"],
                                "metric": metric_name,
                                "value": val_num,
                                "unit": str(item.get("unit_or_scale", "")),
                                "page": page_num,
                            }
                        )
                except (KeyError, TypeError, ValueError):
                    continue

        return row_values, metrics, resp.model, resp.latency_sec

    def compare_papers(
        self,
        doc_ids: list[str],
        *,
        provider_override: BaseLLMProvider | None = None,
    ) -> PaperComparisonResult:
        """Compare 2 or more papers into a structured table and synthesis narrative."""
        if len(doc_ids) < 2:
            raise ValueError("Please select at least 2 papers to compare.")

        papers: list[dict[str, Any]] = []
        all_chunks: list[RetrievedChunk] = []
        per_paper_data: dict[str, dict[str, str]] = {}
        reported_metrics: list[dict[str, Any]] = []
        total_latency = 0.0
        model_used = ""

        for doc_id in doc_ids:
            doc = self.database.get_document(doc_id)
            if not doc or doc["status"] != "processed":
                raise ValueError(
                    f"Paper '{doc_id}' is unavailable or not processed."
                )
            papers.append(doc)
            chunks = self._gather_paper_chunks(doc_id)
            if not chunks:
                raise ValueError(
                    f"No indexed chunks found for '{doc['filename']}'. Please reprocess it."
                )
            all_chunks.extend(chunks)
            row_values, metrics, model_name, lat = self._extract_single_paper_matrix(
                doc, chunks, provider_override=provider_override
            )
            per_paper_data[doc["filename"]] = row_values
            reported_metrics.extend(metrics)
            model_used = model_name
            total_latency += lat

        # Build structured comparison DataFrame
        table_rows = []
        for key, label in COMPARISON_PARAMETERS:
            row: dict[str, Any] = {"Parameter": label}
            for doc in papers:
                col_name = f"{doc['title'][:45]} ({doc['filename']})"
                row[col_name] = per_paper_data[doc["filename"]][key]
            table_rows.append(row)
        comparison_df = pd.DataFrame(table_rows)

        # Generate comparison narrative highlighting similarities, differences, strengths, limitations
        table_json = json.dumps(table_rows, ensure_ascii=False, indent=2)
        synth_system = (
            "You are a senior academic researcher writing a comparative synthesis across multiple papers. "
            "Base your comparison strictly on the extracted parameter table and preserve exact citations "
            "[Paper: <filename>, Page <page_number>]. Do not fabricate findings. "
            "Organize the response into: Similarities, Key Differences, Relative Strengths, and Limitations."
        )
        synth_user = (
            f"Structured Comparison Data:\n{table_json}\n\n"
            "Write a clear, evidence-backed comparative analysis with inline citations."
        )
        synth_resp = self.llm_service.generate(
            [
                {"role": "system", "content": synth_system},
                {"role": "user", "content": synth_user},
            ],
            max_tokens=1800,
            provider_override=provider_override,
        )
        total_latency += synth_resp.latency_sec

        verification = self.citation_manager.verify_response(
            synth_resp.content,
            retrieved_chunks=all_chunks,
            documents=papers,
            strip_invalid=True,
        )

        return PaperComparisonResult(
            papers=papers,
            comparison_df=comparison_df,
            narrative_summary=verification.cleaned_text,
            verification=verification,
            reported_metrics=reported_metrics,
            evidence_chunks=all_chunks,
            model_used=model_used or synth_resp.model,
            latency_sec=round(total_latency, 3),
        )

