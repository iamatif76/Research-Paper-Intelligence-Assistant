"""End-to-end Retrieval-Augmented Generation (RAG) pipeline with strict grounding and citation verification."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from modules.citation_manager import CitationManager, CitationVerificationResult
from modules.database import DatabaseManager
from modules.llm_service import BaseLLMProvider, LLMService
from modules.retriever import RetrievedChunk, Retriever


RAG_SYSTEM_PROMPT = """You are an academic Research Paper Intelligence Assistant.
Your task is to answer the user's question strictly using the provided retrieved document excerpts.

Mandatory Grounding Rules:
1. Prioritize and rely ONLY on the provided document excerpts. Do NOT answer document-specific questions using external or general knowledge.
2. If the provided excerpts do not contain enough evidence to answer the question (or part of it), explicitly state:
   "The uploaded research papers do not contain sufficient evidence to answer this question."
   and explain what is missing.
3. NEVER fabricate research findings, statistics, datasets, author names, algorithms, citations, or page numbers.
4. For every factual claim taken from the excerpts, include an inline citation in this exact format:
   [Paper: <filename>, Page <page_number>]
   or, when a section heading is provided in the excerpt metadata:
   [Paper: <filename>, Page <page_number>, Section: <section_heading>]
5. Copy the exact filename and exact integer page number from the excerpt header.
6. When comparing multiple papers, clearly attribute each finding to its corresponding paper and page."""


@dataclass
class RAGResult:
    """Complete output of a RAG query, including retrieved evidence and citation verification."""

    question: str
    answer: str
    raw_answer: str
    retrieved_chunks: list[RetrievedChunk]
    verification: CitationVerificationResult
    has_sufficient_evidence: bool
    response_time_sec: float
    model_used: str = ""
    provider_used: str = ""
    retrieval_time_sec: float = 0.0
    generation_time_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "verified_citations": [c.to_dict() for c in self.verification.verified_citations],
            "unretrieved_citations": [c.to_dict() for c in self.verification.unretrieved_citations],
            "invalid_citations": [c.to_dict() for c in self.verification.invalid_citations],
            "verification_summary": self.verification.to_summary_dict(),
            "has_sufficient_evidence": self.has_sufficient_evidence,
            "response_time_sec": self.response_time_sec,
            "model_used": self.model_used,
            "provider_used": self.provider_used,
            "retrieval_time_sec": self.retrieval_time_sec,
            "generation_time_sec": self.generation_time_sec,
        }


def format_evidence_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a structured context block with provenance headers."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        section = chunk.section_heading or "Unspecified"
        blocks.append(
            f"--- Evidence {idx} ---\n"
            f"Paper Title: {chunk.paper_title}\n"
            f"Filename: {chunk.filename}\n"
            f"Page: {chunk.page_number}\n"
            f"Section: {section}\n"
            f"Similarity Score: {chunk.score:.4f}\n"
            f"Excerpt:\n{chunk.text}"
        )
    return "\n\n".join(blocks)


class RAGPipeline:
    """Coordinates retrieval, prompt construction, LLM generation, and citation verification."""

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

    @staticmethod
    def _is_multi_paper_query(question: str, selected_doc_ids: list[str] | None) -> bool:
        if not selected_doc_ids or len(selected_doc_ids) < 2:
            return False
        q_low = question.lower()
        comparative_terms = (
            "compare",
            "differ",
            "difference",
            "common",
            "across",
            "both",
            "which paper",
            "papers",
            "versus",
            "vs",
        )
        return any(term in q_low for term in comparative_terms)

    def answer_question(
        self,
        question: str,
        *,
        doc_ids: list[str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        balanced_multi_doc: bool | None = None,
        provider_override: BaseLLMProvider | None = None,
    ) -> RAGResult:
        """Execute full RAG workflow: retrieve -> generate -> verify citations."""
        total_start = time.perf_counter()
        documents = self.database.list_documents(status="processed")
        if not documents:
            empty_verif = CitationVerificationResult(
                cleaned_text="",
                verified_citations=[],
                unretrieved_citations=[],
                invalid_citations=[],
                total_citations_found=0,
                citation_accuracy=None,
            )
            msg = (
                "No processed research papers are currently available in the Research Library. "
                "Please upload at least one readable PDF paper first."
            )
            return RAGResult(
                question=question,
                answer=msg,
                raw_answer=msg,
                retrieved_chunks=[],
                verification=empty_verif,
                has_sufficient_evidence=False,
                response_time_sec=round(time.perf_counter() - total_start, 3),
            )

        target_doc_ids = doc_ids if doc_ids is not None else [d["doc_id"] for d in documents]
        if not target_doc_ids:
            empty_verif = CitationVerificationResult(
                cleaned_text="",
                verified_citations=[],
                unretrieved_citations=[],
                invalid_citations=[],
                total_citations_found=0,
                citation_accuracy=None,
            )
            msg = "No research papers are selected. Please select one or more papers to query."
            return RAGResult(
                question=question,
                answer=msg,
                raw_answer=msg,
                retrieved_chunks=[],
                verification=empty_verif,
                has_sufficient_evidence=False,
                response_time_sec=round(time.perf_counter() - total_start, 3),
            )

        # Step 1: Retrieve relevant document chunks
        ret_start = time.perf_counter()
        use_balanced = (
            balanced_multi_doc
            if balanced_multi_doc is not None
            else self._is_multi_paper_query(question, target_doc_ids)
        )
        if use_balanced and len(target_doc_ids) > 1:
            per_doc = max(2, (top_k or 6) // len(target_doc_ids) + 1)
            chunks = self.retriever.retrieve_balanced_across_docs(
                question, doc_ids=target_doc_ids, chunks_per_doc=per_doc
            )
        else:
            chunks = self.retriever.retrieve(
                question, top_k=top_k, doc_ids=target_doc_ids
            )
        retrieval_time = round(time.perf_counter() - ret_start, 3)

        if not chunks:
            empty_verif = CitationVerificationResult(
                cleaned_text="",
                verified_citations=[],
                unretrieved_citations=[],
                invalid_citations=[],
                total_citations_found=0,
                citation_accuracy=None,
            )
            msg = (
                "The uploaded research papers do not contain sufficient evidence to answer this question "
                "(no document chunks matched the semantic query above the similarity threshold)."
            )
            return RAGResult(
                question=question,
                answer=msg,
                raw_answer=msg,
                retrieved_chunks=[],
                verification=empty_verif,
                has_sufficient_evidence=False,
                response_time_sec=round(time.perf_counter() - total_start, 3),
                retrieval_time_sec=retrieval_time,
            )

        # Step 2: Build grounded messages
        context_block = format_evidence_context(chunks)
        messages: list[dict[str, str]] = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
        if chat_history:
            for turn in chat_history[-4:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:1200]})

        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Retrieved Research Paper Evidence:\n{context_block}\n\n"
            "Instructions:\n"
            "- Answer accurately using ONLY the retrieved evidence above.\n"
            "- Cite every factual claim using [Paper: <filename>, Page <page_number>] "
            "(add ', Section: <section_heading>' when known).\n"
            "- If evidence is insufficient for any part of the question, state that clearly."
        )
        messages.append({"role": "user", "content": user_prompt})

        # Step 3: Call LLM
        llm_resp = self.llm_service.generate(
            messages, provider_override=provider_override
        )

        # Step 4: Verify citations against real documents and retrieved chunks
        verification = self.citation_manager.verify_response(
            llm_resp.content,
            retrieved_chunks=chunks,
            documents=documents,
            strip_invalid=True,
        )

        insufficient_phrases = (
            "do not contain sufficient evidence",
            "not contain enough evidence",
            "not reported in the uploaded",
            "insufficient evidence",
        )
        has_sufficient = not any(
            phrase in verification.cleaned_text.lower()
            for phrase in insufficient_phrases
        )

        total_time = round(time.perf_counter() - total_start, 3)
        return RAGResult(
            question=question,
            answer=verification.cleaned_text,
            raw_answer=llm_resp.content,
            retrieved_chunks=chunks,
            verification=verification,
            has_sufficient_evidence=has_sufficient,
            response_time_sec=total_time,
            model_used=llm_resp.model,
            provider_used=llm_resp.provider,
            retrieval_time_sec=retrieval_time,
            generation_time_sec=llm_resp.latency_sec,
        )

