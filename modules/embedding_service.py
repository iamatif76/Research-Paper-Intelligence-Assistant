"""Configurable Sentence Transformers embedding service."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingServiceError(RuntimeError):
    """Raised when the embedding model cannot be loaded or fails during inference."""


class BaseEmbeddingService(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured embedding model identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimensionality."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of passages into normalized float32 vectors of shape (N, D)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized float32 vector of shape (D,)."""


class SentenceTransformerEmbeddingService(BaseEmbeddingService):
    """Embedding service backed by Sentence Transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model = None
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            self._dimension = int(self._model.get_sentence_embedding_dimension())
            return self._model
        except Exception as exc:
            raise EmbeddingServiceError(
                f"Failed to load SentenceTransformer model '{self._model_name}'. "
                "Ensure 'sentence-transformers' is installed and the model can be downloaded or cached locally. "
                f"Details: {exc}"
            ) from exc

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        assert self._dimension is not None
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = self._dimension or 384
            return np.zeros((0, dim), dtype=np.float32)
        model = self._load_model()
        try:
            vectors = model.encode(
                list(texts),
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise EmbeddingServiceError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            raise ValueError("Query string for embedding must not be empty.")
        vectors = self.embed_texts([query.strip()])
        return vectors[0]

