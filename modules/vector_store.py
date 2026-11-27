"""FAISS-backed persistent vector store with metadata filtering and document deletion."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from modules.text_chunker import TextChunk

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised on vector index read/write or dimensionality errors."""


class BaseVectorStore(ABC):
    """Abstract interface for vector storage backends."""

    @abstractmethod
    def add_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray) -> int:
        """Persist chunks and their embeddings; returns number added."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 6,
        doc_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Return ranked chunk dicts with similarity scores."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> int:
        """Delete all vectors and metadata belonging to doc_id; returns count removed."""

    @abstractmethod
    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        """Return all stored chunk metadata for a document."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed chunks."""


class FAISSVectorStore(BaseVectorStore):
    """Persistent FAISS IndexFlatIP (cosine similarity on L2-normalized vectors) store."""

    def __init__(self, store_dir: Path | str) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.store_dir / "faiss.index"
        self.meta_path = self.store_dir / "chunks_metadata.json"

        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self._index = faiss.read_index(str(self.index_path))
                self._chunks = json.loads(
                    self.meta_path.read_text(encoding="utf-8")
                )
                if self._index.ntotal != len(self._chunks):
                    logger.warning(
                        "FAISS index count (%d) != metadata count (%d). Resetting mismatch safely.",
                        self._index.ntotal,
                        len(self._chunks),
                    )
                    min_len = min(self._index.ntotal, len(self._chunks))
                    self._chunks = self._chunks[:min_len]
            except Exception as exc:
                logger.error("Failed to load FAISS vector store: %s", exc)
                self._index = None
                self._chunks = []
        else:
            self._index = None
            self._chunks = []

    def _save(self) -> None:
        if self._index is not None:
            faiss.write_index(self._index, str(self.index_path))
        elif self.index_path.exists():
            self.index_path.unlink()
        self.meta_path.write_text(
            json.dumps(self._chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    def add_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray) -> int:
        if not chunks:
            return 0
        arr = self._normalize(embeddings)
        if arr.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding rows ({arr.shape[0]})."
            )

        dim = arr.shape[1]
        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
        elif self._index.d != dim:
            raise VectorStoreError(
                f"Embedding dimension ({dim}) does not match existing FAISS index dimension ({self._index.d}). "
                "If you changed the embedding model, please reprocess your documents."
            )

        # Remove existing chunks for any doc_id being re-indexed to prevent duplicates
        incoming_doc_ids = {c.doc_id for c in chunks}
        if any(c["doc_id"] in incoming_doc_ids for c in self._chunks):
            for doc_id in incoming_doc_ids:
                self.delete_document(doc_id)
            if self._index is None:
                self._index = faiss.IndexFlatIP(dim)

        self._index.add(arr)
        self._chunks.extend([c.to_dict() for c in chunks])
        self._save()
        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 6,
        doc_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        if self._index is None or self._index.ntotal == 0 or not self._chunks:
            return []

        q = self._normalize(query_embedding)
        if q.shape[1] != self._index.d:
            raise VectorStoreError(
                f"Query embedding dimension ({q.shape[1]}) does not match FAISS index dimension ({self._index.d})."
            )

        if doc_ids is not None:
            allowed = set(doc_ids)
            if not allowed:
                return []
            candidate_indices = [
                idx for idx, chunk in enumerate(self._chunks) if chunk["doc_id"] in allowed
            ]
            if not candidate_indices:
                return []
            vectors = np.vstack(
                [self._index.reconstruct(idx) for idx in candidate_indices]
            )
            scores = np.dot(vectors, q[0])
            order = np.argsort(scores)[::-1][:top_k]
            results: list[dict[str, Any]] = []
            for pos in order:
                score = float(scores[pos])
                if score < min_score:
                    continue
                chunk_copy = dict(self._chunks[candidate_indices[int(pos)]])
                chunk_copy["score"] = round(score, 4)
                results.append(chunk_copy)
            return results

        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            f_score = float(score)
            if f_score < min_score:
                continue
            chunk_copy = dict(self._chunks[int(idx)])
            chunk_copy["score"] = round(f_score, 4)
            results.append(chunk_copy)
        return results

    def delete_document(self, doc_id: str) -> int:
        if not self._chunks:
            return 0
        keep_indices = [
            idx for idx, c in enumerate(self._chunks) if c["doc_id"] != doc_id
        ]
        removed = len(self._chunks) - len(keep_indices)
        if removed == 0:
            return 0

        if not keep_indices:
            self._index = None
            self._chunks = []
            self._save()
            return removed

        assert self._index is not None
        dim = self._index.d
        remaining_vectors = np.vstack(
            [self._index.reconstruct(idx) for idx in keep_indices]
        )
        new_index = faiss.IndexFlatIP(dim)
        new_index.add(remaining_vectors)
        self._index = new_index
        self._chunks = [self._chunks[idx] for idx in keep_indices]
        self._save()
        return removed

    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        return [dict(c) for c in self._chunks if c["doc_id"] == doc_id]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._index = None
        self._chunks = []
        self._save()

