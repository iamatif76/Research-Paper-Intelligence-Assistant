"""Semantic retriever over indexed research paper chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modules.embedding_service import BaseEmbeddingService
from modules.vector_store import BaseVectorStore


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with provenance and similarity score."""

    chunk_id: str
    doc_id: str
    paper_title: str
    filename: str
    page_number: int
    section_heading: str
    chunk_index: int
    text: str
    score: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetrievedChunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            paper_title=str(data["paper_title"]),
            filename=str(data["filename"]),
            page_number=int(data["page_number"]),
            section_heading=str(data.get("section_heading", "")),
            chunk_index=int(data.get("chunk_index", 0)),
            text=str(data["text"]),
            score=float(data.get("score", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "paper_title": self.paper_title,
            "filename": self.filename,
            "page_number": self.page_number,
            "section_heading": self.section_heading,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "score": self.score,
        }


class Retriever:
    """Converts queries into embeddings and retrieves relevant chunks from the vector store."""

    def __init__(
        self,
        embedding_service: BaseEmbeddingService,
        vector_store: BaseVectorStore,
        *,
        default_top_k: int = 6,
        min_similarity_score: float = 0.15,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.min_similarity_score = min_similarity_score

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k semantically relevant chunks across all or selected papers."""
        if not query or not query.strip():
            return []
        if self.vector_store.count() == 0:
            return []

        q_vec = self.embedding_service.embed_query(query)
        raw_hits = self.vector_store.search(
            q_vec,
            top_k=top_k or self.default_top_k,
            doc_ids=doc_ids,
            min_score=self.min_similarity_score if min_score is None else min_score,
        )
        return [RetrievedChunk.from_dict(hit) for hit in raw_hits]

    def retrieve_balanced_across_docs(
        self,
        query: str,
        *,
        doc_ids: list[str],
        chunks_per_doc: int = 3,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve up to chunks_per_doc from each selected document for fair multi-paper synthesis."""
        if not query or not query.strip() or not doc_ids or self.vector_store.count() == 0:
            return []

        q_vec = self.embedding_service.embed_query(query)
        score_floor = self.min_similarity_score if min_score is None else min_score
        collected: list[RetrievedChunk] = []
        for doc_id in doc_ids:
            hits = self.vector_store.search(
                q_vec,
                top_k=chunks_per_doc,
                doc_ids=[doc_id],
                min_score=score_floor,
            )
            collected.extend(RetrievedChunk.from_dict(h) for h in hits)

        collected.sort(key=lambda c: c.score, reverse=True)
        return collected

