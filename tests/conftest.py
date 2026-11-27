"""Shared pytest fixtures: synthetic multi-page PDFs, deterministic embedder, and mock LLM."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import pymupdf as fitz
import numpy as np
import pytest

from modules.embedding_service import BaseEmbeddingService
from modules.llm_service import BaseLLMProvider, LLMResponse


def build_pdf_bytes(title: str, pages_text: list[str], author: str = "Test Author") -> bytes:
    """Create a real multi-page PDF in memory using PyMuPDF."""
    doc = fitz.open()
    doc.set_metadata({"title": title, "author": author, "creationDate": "D:20240501120000"})
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 60), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class DeterministicEmbeddingService(BaseEmbeddingService):
    """Fast deterministic n-gram hashing embedder for offline unit/integration testing."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return "deterministic-test-embedder"

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self._dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class StubLLMProvider(BaseLLMProvider):
    """Deterministic stub LLM provider returning scripted responses for pipeline tests."""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.last_messages: list[dict[str, str]] = []

    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def model_name(self) -> str:
        return "stub-llm"

    def health_check(self) -> tuple[bool, str]:
        return True, "Stub ready"

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1500,
    ) -> LLMResponse:
        self.last_messages = messages
        return LLMResponse(
            content=self.response_text,
            model="stub-llm",
            provider="stub",
            latency_sec=0.01,
        )


@pytest.fixture
def sample_paper_a_bytes() -> bytes:
    return build_pdf_bytes(
        title="Efficient Transformer Retrieval for Academic QA",
        author="Alice Smith, Bob Jones",
        pages_text=[
            (
                "Efficient Transformer Retrieval for Academic QA\n\n"
                "Abstract\n"
                "We propose DualAttn-RAG, a dense retrieval framework for question answering on scientific papers.\n\n"
                "1. Introduction\n"
                "Academic literature grows rapidly, making manual synthesis difficult."
            ),
            (
                "2. Methodology\n"
                "Our method uses a bi-encoder transformer trained with contrastive loss on the SciQA-50k dataset.\n\n"
                "3. Experimental Results\n"
                "DualAttn-RAG achieves 89.4% accuracy and 0.86 F1 score, outperforming BM25 baselines.\n\n"
                "4. Limitations\n"
                "The model requires high GPU memory and was only tested on English computer science papers."
            ),
        ],
    )


@pytest.fixture
def sample_paper_b_bytes() -> bytes:
    return build_pdf_bytes(
        title="Graph-Augmented Summarization of Biomedical Literature",
        author="Carol Lee",
        pages_text=[
            (
                "Graph-Augmented Summarization of Biomedical Literature\n\n"
                "Abstract\n"
                "We introduce BioGraphSum, combining citation graphs with BART summarization.\n\n"
                "2. Dataset and Evaluation\n"
                "Experiments on PubMed-Sum demonstrate a ROUGE-L score of 44.2."
            ),
            (
                "3. Future Work\n"
                "Future work should extend the graph encoder to multi-modal figures and tables."
            ),
        ],
    )

