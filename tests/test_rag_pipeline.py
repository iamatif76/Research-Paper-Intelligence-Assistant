"""Integration tests for RAG pipeline, SQLite persistence, summarization, comparison, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from config.settings import Settings
from modules.citation_manager import CitationManager
from modules.database import DatabaseManager
from modules.evaluator import EvaluationCase, RAGEvaluator
from modules.llm_service import LLMService
from modules.paper_comparator import PaperComparator
from modules.pdf_processor import PDFProcessor
from modules.rag_pipeline import RAGPipeline
from modules.research_gap_analyzer import ResearchGapAnalyzer
from modules.retriever import Retriever
from modules.summarizer import PaperSummarizer
from modules.text_chunker import TextChunker
from modules.vector_store import FAISSVectorStore
from tests.conftest import DeterministicEmbeddingService, StubLLMProvider


def _setup_workspace(tmp_path: Path, sample_a: bytes, sample_b: bytes):
    db = DatabaseManager(tmp_path / "test.db")
    proc = PDFProcessor(enable_ocr_fallback=False)
    chunker = TextChunker(chunk_size_words=60, chunk_overlap_words=10)
    emb = DeterministicEmbeddingService()
    store = FAISSVectorStore(tmp_path / "vec")

    for doc_id, fname, raw in [
        ("doc_a", "paper_a.pdf", sample_a),
        ("doc_b", "paper_b.pdf", sample_b),
    ]:
        pdoc = proc.process_bytes(raw, fname, doc_id=doc_id)
        db.insert_document(
            doc_id=pdoc.doc_id,
            filename=pdoc.filename,
            title=pdoc.title,
            authors=pdoc.authors,
            publication_year=pdoc.publication_year,
            page_count=pdoc.page_count,
            file_hash=pdoc.file_hash,
            file_size_bytes=pdoc.file_size_bytes,
            file_path=str(tmp_path / fname),
            status=pdoc.status,
            keywords=pdoc.keywords,
        )
        db.insert_pages(
            pdoc.doc_id,
            [{"page_number": p.page_number, "text": p.text, "sections": p.sections} for p in pdoc.pages],
        )
        chunks = chunker.chunk_document(
            doc_id=pdoc.doc_id, paper_title=pdoc.title, filename=pdoc.filename, pages=pdoc.pages
        )
        store.add_chunks(chunks, emb.embed_texts([c.text for c in chunks]))

    retriever = Retriever(emb, store, default_top_k=4, min_similarity_score=-1.0)
    settings = Settings()
    llm_service = LLMService(settings)
    cm = CitationManager()
    rag = RAGPipeline(
        retriever=retriever, llm_service=llm_service, citation_manager=cm, database=db
    )
    return db, retriever, llm_service, cm, rag, emb


def test_rag_pipeline_answers_and_verifies_citations(
    tmp_path: Path, sample_paper_a_bytes: bytes, sample_paper_b_bytes: bytes
) -> None:
    db, retriever, llm_service, cm, rag, emb = _setup_workspace(
        tmp_path, sample_paper_a_bytes, sample_paper_b_bytes
    )
    stub = StubLLMProvider(
        "DualAttn-RAG achieves 89.4% accuracy on SciQA-50k [Paper: paper_a.pdf, Page 2]."
    )
    result = rag.answer_question(
        "What accuracy does DualAttn-RAG achieve?",
        doc_ids=["doc_a"],
        provider_override=stub,
    )
    assert result.has_sufficient_evidence is True
    assert len(result.verification.verified_citations) == 1
    assert result.verification.verified_citations[0].filename == "paper_a.pdf"

    # Evaluation module runs cleanly and produces real measured metrics
    evaluator = RAGEvaluator(
        retriever=retriever,
        rag_pipeline=rag,
        embedding_service=emb,
        database=db,
    )
    eval_out = evaluator.evaluate(
        [
            EvaluationCase(
                question_id="T1",
                question="What accuracy does DualAttn-RAG achieve on SciQA-50k?",
                expected_filenames=["paper_a.pdf"],
                expected_keywords=["89.4", "accuracy"],
            )
        ],
        top_k=3,
        include_generation=True,
        provider_override=stub,
    )
    assert eval_out["metrics"]["mean_precision_at_k"] > 0
    assert eval_out["metrics"]["citation_correctness_rate"] == 1.0


def test_summarizer_comparator_and_gap_analyzer(
    tmp_path: Path, sample_paper_a_bytes: bytes, sample_paper_b_bytes: bytes
) -> None:
    db, retriever, llm_service, cm, _, _ = _setup_workspace(
        tmp_path, sample_paper_a_bytes, sample_paper_b_bytes
    )

    summary_json = json.dumps(
        {
            "abstract_summary": "Proposes DualAttn-RAG [Paper: paper_a.pdf, Page 1].",
            "research_problem": "Manual synthesis difficulty [Paper: paper_a.pdf, Page 1].",
            "objectives": "Dense academic retrieval.",
            "main_contributions": "DualAttn-RAG architecture [Paper: paper_a.pdf, Page 1].",
            "methodology": "Bi-encoder with contrastive loss [Paper: paper_a.pdf, Page 2].",
            "dataset": "SciQA-50k [Paper: paper_a.pdf, Page 2].",
            "experimental_results": "89.4% accuracy [Paper: paper_a.pdf, Page 2].",
            "limitations": "High GPU memory [Paper: paper_a.pdf, Page 2].",
            "future_work": "Not reported in the retrieved sections of the paper.",
        }
    )
    summarizer = PaperSummarizer(
        retriever=retriever, llm_service=llm_service, citation_manager=cm, database=db
    )
    sum_res = summarizer.summarize_paper(
        "doc_a",
        style="Short summary",
        provider_override=StubLLMProvider(summary_json),
    )
    assert "DualAttn-RAG" in sum_res.sections["abstract_summary"]
    assert len(sum_res.verification.verified_citations) >= 1

    # Comparator
    comp_stub = StubLLMProvider(
        json.dumps(
            {
                "research_problem": "QA / Summarization [Paper: paper_a.pdf, Page 1]",
                "objectives": "Improve accuracy",
                "methodology": "Transformer / Graph",
                "algorithms_or_models": "DualAttn-RAG",
                "dataset": "SciQA-50k",
                "evaluation_metrics": "Accuracy",
                "experimental_results": "89.4%",
                "limitations": "GPU memory",
                "future_work": "Not reported in the paper",
                "numeric_metrics": [],
            }
        )
    )
    comparator = PaperComparator(
        retriever=retriever, llm_service=llm_service, citation_manager=cm, database=db
    )
    comp_res = comparator.compare_papers(["doc_a", "doc_b"], provider_override=comp_stub)
    assert len(comp_res.comparison_df) == 9

    # Gap Analyzer
    gap_stub = StubLLMProvider(
        json.dumps(
            {
                "explicit_limitations_and_future_work": [
                    {
                        "gap_description": "High GPU memory and English-only scope",
                        "category": "Methodological Limitation",
                        "supporting_evidence": "Requires high GPU memory [Paper: paper_a.pdf, Page 2]",
                        "citations": "[Paper: paper_a.pdf, Page 2]",
                        "why_it_matters": "Limits deployment on consumer hardware.",
                        "future_research_direction": "Quantization and multilingual evaluation.",
                    }
                ],
                "inferred_research_gaps": [
                    {
                        "gap_description": "Neither paper evaluates cross-lingual retrieval-augmented summarization.",
                        "category": "Missing Dataset / Scenario",
                        "supporting_evidence": "Paper A focuses on English QA [Paper: paper_a.pdf, Page 2].",
                        "citations": "[Paper: paper_a.pdf, Page 2]",
                        "why_it_matters": "Academic corpora span multiple languages.",
                        "future_research_direction": "Benchmark multilingual scientific synthesis.",
                    }
                ],
            }
        )
    )
    gap_analyzer = ResearchGapAnalyzer(
        retriever=retriever, llm_service=llm_service, citation_manager=cm, database=db
    )
    gap_res = gap_analyzer.analyze_gaps(["doc_a", "doc_b"], provider_override=gap_stub)
    assert len(gap_res.explicit_gaps) == 1
    assert len(gap_res.inferred_gaps) == 1

    # Exporters (PDF, TXT, CSV)
    from modules.exporter import (
        export_comparison_csv,
        export_gaps_pdf,
        export_gaps_txt,
        export_summary_pdf,
        export_summary_txt,
    )

    summary_pdf = export_summary_pdf(sum_res)
    assert summary_pdf.startswith(b"%PDF-")
    assert "DualAttn-RAG" in export_summary_txt(sum_res)
    assert "Research problem" in export_comparison_csv(comp_res.comparison_df)
    gaps_pdf = export_gaps_pdf(gap_res)
    assert gaps_pdf.startswith(b"%PDF-")
    assert "EXPLICIT LIMITATIONS" in export_gaps_txt(gap_res)


def test_rag_pipeline_refuses_when_no_matching_evidence(
    tmp_path: Path, sample_paper_a_bytes: bytes, sample_paper_b_bytes: bytes
) -> None:
    db, retriever, llm_service, cm, rag, _ = _setup_workspace(
        tmp_path, sample_paper_a_bytes, sample_paper_b_bytes
    )
    # Set high similarity threshold so unrelated query yields 0 chunks
    retriever.min_similarity_score = 0.99
    stub = StubLLMProvider("Should not be called")
    result = rag.answer_question(
        "quantum entanglement black hole thermodynamics",
        provider_override=stub,
    )
    assert result.has_sufficient_evidence is False
    assert "do not contain sufficient evidence" in result.answer.lower()
    assert stub.last_messages == []


