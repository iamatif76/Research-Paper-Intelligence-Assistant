"""Quantitative RAG evaluation module measuring retrieval, citation, faithfulness, relevance, and latency."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modules.database import DatabaseManager
from modules.embedding_service import BaseEmbeddingService
from modules.llm_service import BaseLLMProvider, LLMServiceError
from modules.rag_pipeline import RAGPipeline
from modules.retriever import RetrievedChunk, Retriever


@dataclass
class EvaluationCase:
    """A single benchmark question with expected source document(s) and key concepts."""

    question_id: str
    question: str
    expected_filenames: list[str]
    expected_keywords: list[str]
    reference_answer: str = ""
    expected_pages: list[int] | None = None


def load_eval_dataset(dataset_path: Path | str) -> list[EvaluationCase]:
    """Load evaluation test cases from JSON file."""
    path = Path(dataset_path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases: list[EvaluationCase] = []
    for idx, item in enumerate(raw, start=1):
        cases.append(
            EvaluationCase(
                question_id=str(item.get("question_id", f"Q{idx}")),
                question=str(item["question"]),
                expected_filenames=[str(x) for x in item.get("expected_filenames", [])],
                expected_keywords=[str(x) for x in item.get("expected_keywords", [])],
                reference_answer=str(item.get("reference_answer", "")),
                expected_pages=item.get("expected_pages"),
            )
        )
    return cases


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def _compute_retrieval_metrics_for_case(
    retrieved: list[RetrievedChunk],
    expected_filenames: list[str],
    expected_keywords: list[str],
    k: int,
) -> dict[str, float]:
    """Compute Precision@K, Recall@K, and Reciprocal Rank for one query."""
    top_chunks = retrieved[:k]
    if not top_chunks:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}

    expected_lower = {f.lower() for f in expected_filenames if f}
    kw_lower = [kw.lower() for kw in expected_keywords if kw]

    def _is_relevant(chunk: RetrievedChunk) -> bool:
        fname_match = (
            chunk.filename.lower() in expected_lower if expected_lower else True
        )
        if not fname_match:
            return False
        if not kw_lower:
            return True
        text_low = chunk.text.lower()
        return any(kw in text_low for kw in kw_lower)

    rel_flags = [_is_relevant(c) for c in top_chunks]
    relevant_hits = sum(1 for flag in rel_flags if flag)
    precision = relevant_hits / len(top_chunks)

    # Recall over expected documents (or 1 if keyword-based single target)
    if expected_lower:
        found_docs = {
            c.filename.lower()
            for c, is_rel in zip(top_chunks, rel_flags)
            if is_rel
        }
        recall = len(found_docs) / len(expected_lower)
    else:
        recall = 1.0 if relevant_hits > 0 else 0.0

    rr = 0.0
    for rank, flag in enumerate(rel_flags, start=1):
        if flag:
            rr = 1.0 / rank
            break

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "mrr": round(rr, 4),
    }


def _compute_faithfulness_score(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    embedding_service: BaseEmbeddingService,
) -> float:
    """Measure faithfulness of answer sentences against retrieved chunks via semantic + lexical overlap."""
    if not answer.strip() or not retrieved_chunks:
        return 0.0
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", answer.strip())
        if len(s.strip().split()) >= 5
    ]
    if not sentences:
        sentences = [answer.strip()]

    chunk_texts = [c.text for c in retrieved_chunks]
    chunk_vecs = embedding_service.embed_texts(chunk_texts)
    sent_vecs = embedding_service.embed_texts(sentences)

    supported_scores: list[float] = []
    for s_vec in sent_vecs:
        sims = [_cosine_similarity(s_vec, c_vec) for c_vec in chunk_vecs]
        best_sim = max(sims) if sims else 0.0
        # Clamp cosine similarity to [0, 1]
        supported_scores.append(max(0.0, min(1.0, best_sim)))

    return round(float(np.mean(supported_scores)), 4)


def _compute_answer_relevance(
    question: str,
    answer: str,
    expected_keywords: list[str],
    reference_answer: str,
    embedding_service: BaseEmbeddingService,
) -> float:
    """Measure answer relevance using embedding similarity to question/reference plus keyword coverage."""
    if not answer.strip():
        return 0.0
    target_text = reference_answer.strip() if reference_answer.strip() else question.strip()
    vecs = embedding_service.embed_texts([target_text, answer.strip()])
    sem_sim = max(0.0, min(1.0, _cosine_similarity(vecs[0], vecs[1])))

    if expected_keywords:
        ans_low = answer.lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in ans_low)
        kw_cov = hits / len(expected_keywords)
        return round(0.65 * sem_sim + 0.35 * kw_cov, 4)
    return round(sem_sim, 4)


class RAGEvaluator:
    """Runs live retrieval and end-to-end RAG benchmarks without hardcoded scores."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        rag_pipeline: RAGPipeline,
        embedding_service: BaseEmbeddingService,
        database: DatabaseManager,
    ) -> None:
        self.retriever = retriever
        self.rag_pipeline = rag_pipeline
        self.embedding_service = embedding_service
        self.database = database

    def build_auto_cases_from_library(self, max_cases: int = 5) -> list[EvaluationCase]:
        """Generate grounded evaluation cases from actual uploaded papers when no custom cases match."""
        docs = self.database.list_documents(status="processed")
        cases: list[EvaluationCase] = []
        templates = [
            ("What is the main contribution and proposed methodology of {title}?", ["method", "propose"]),
            ("What dataset and evaluation metrics are used in {title}?", ["dataset", "metric", "evaluat"]),
            ("What experimental results are reported in {title}?", ["result", "accuracy", "performance"]),
            ("What limitations or future work are discussed in {title}?", ["limitation", "future"]),
        ]
        idx = 1
        for doc in docs:
            for tmpl, kws in templates:
                if len(cases) >= max_cases:
                    return cases
                cases.append(
                    EvaluationCase(
                        question_id=f"AUTO-{idx}",
                        question=tmpl.format(title=doc["title"]),
                        expected_filenames=[doc["filename"]],
                        expected_keywords=kws,
                    )
                )
                idx += 1
        return cases

    def evaluate(
        self,
        cases: list[EvaluationCase],
        *,
        top_k: int = 5,
        include_generation: bool = True,
        provider_override: BaseLLMProvider | None = None,
        run_name: str = "Evaluation Run",
        save_run: bool = True,
    ) -> dict[str, Any]:
        """Execute evaluation across all cases and return measured metrics and per-question details."""
        if not cases:
            raise ValueError("No evaluation cases provided.")

        docs = self.database.list_documents(status="processed")
        if not docs:
            raise ValueError(
                "No processed documents in the Research Library. Upload papers before running evaluation."
            )

        details: list[dict[str, Any]] = []
        precisions: list[float] = []
        recalls: list[float] = []
        mrrs: list[float] = []
        retrieval_times: list[float] = []
        total_times: list[float] = []
        citation_correctness_rates: list[float] = []
        citation_completeness_flags: list[float] = []
        relevances: list[float] = []
        faithfulness_scores: list[float] = []
        generation_errors: list[str] = []

        for case in cases:
            t0 = time.perf_counter()
            retrieved = self.retriever.retrieve(
                case.question, top_k=top_k, min_score=-1.0
            )
            ret_time = round(time.perf_counter() - t0, 4)
            retrieval_times.append(ret_time)

            ret_metrics = _compute_retrieval_metrics_for_case(
                retrieved,
                case.expected_filenames,
                case.expected_keywords,
                k=top_k,
            )
            precisions.append(ret_metrics["precision_at_k"])
            recalls.append(ret_metrics["recall_at_k"])
            mrrs.append(ret_metrics["mrr"])

            row: dict[str, Any] = {
                "question_id": case.question_id,
                "question": case.question,
                "expected_filenames": case.expected_filenames,
                "retrieved_sources": [
                    f"{c.filename} (p.{c.page_number}, score={c.score:.3f})"
                    for c in retrieved[:top_k]
                ],
                "precision_at_k": ret_metrics["precision_at_k"],
                "recall_at_k": ret_metrics["recall_at_k"],
                "mrr": ret_metrics["mrr"],
                "retrieval_time_sec": ret_time,
            }

            if include_generation:
                try:
                    rag_res = self.rag_pipeline.answer_question(
                        case.question,
                        top_k=top_k,
                        provider_override=provider_override,
                    )
                    total_times.append(rag_res.response_time_sec)
                    verif = rag_res.verification
                    if verif.citation_accuracy is not None:
                        citation_correctness_rates.append(verif.citation_accuracy)
                    citation_completeness_flags.append(
                        1.0 if len(verif.verified_citations) > 0 else 0.0
                    )

                    rel = _compute_answer_relevance(
                        case.question,
                        rag_res.answer,
                        case.expected_keywords,
                        case.reference_answer,
                        self.embedding_service,
                    )
                    faith = _compute_faithfulness_score(
                        rag_res.answer,
                        rag_res.retrieved_chunks,
                        self.embedding_service,
                    )
                    relevances.append(rel)
                    faithfulness_scores.append(faith)

                    row.update(
                        {
                            "answer_preview": rag_res.answer[:320],
                            "verified_citations": len(verif.verified_citations),
                            "invalid_citations": len(verif.invalid_citations),
                            "citation_accuracy": verif.citation_accuracy,
                            "answer_relevance": rel,
                            "faithfulness": faith,
                            "total_time_sec": rag_res.response_time_sec,
                            "model_used": rag_res.model_used,
                        }
                    )
                except LLMServiceError as exc:
                    generation_errors.append(f"{case.question_id}: {exc}")
                    row["generation_error"] = str(exc)

            details.append(row)

        metrics: dict[str, Any] = {
            "num_questions": len(cases),
            "top_k": top_k,
            "include_generation": include_generation,
            "mean_precision_at_k": round(float(np.mean(precisions)), 4),
            "mean_recall_at_k": round(float(np.mean(recalls)), 4),
            "mean_mrr": round(float(np.mean(mrrs)), 4),
            "avg_retrieval_time_sec": round(float(np.mean(retrieval_times)), 4),
            "citation_correctness_rate": (
                round(float(np.mean(citation_correctness_rates)), 4)
                if citation_correctness_rates
                else None
            ),
            "citation_completeness_rate": (
                round(float(np.mean(citation_completeness_flags)), 4)
                if citation_completeness_flags
                else None
            ),
            "avg_answer_relevance": (
                round(float(np.mean(relevances)), 4) if relevances else None
            ),
            "avg_faithfulness": (
                round(float(np.mean(faithfulness_scores)), 4)
                if faithfulness_scores
                else None
            ),
            "avg_response_time_sec": (
                round(float(np.mean(total_times)), 4) if total_times else None
            ),
            "generation_errors": generation_errors,
        }

        config = {
            "top_k": top_k,
            "include_generation": include_generation,
            "embedding_model": self.embedding_service.model_name,
            "num_library_docs": len(docs),
        }

        if save_run:
            self.database.save_evaluation_run(
                run_name=run_name,
                config=config,
                metrics=metrics,
                details=details,
            )

        return {"metrics": metrics, "details": details, "config": config}

