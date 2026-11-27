"""Centralized application settings loaded from environment variables and defaults."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed configuration for the Research Paper Intelligence Assistant."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    vector_store_dir: Path = BASE_DIR / "data" / "vector_store"
    database_dir: Path = BASE_DIR / "data" / "database"
    database_path: Path = BASE_DIR / "data" / "database" / "research_assistant.db"
    eval_dataset_path: Path = BASE_DIR / "data" / "eval_dataset.json"

    # LLM Provider
    llm_provider: Literal["ollama", "openai_compatible"] = Field(
        default="ollama", validation_alias="LLM_PROVIDER"
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="qwen2.5:3b", validation_alias="OLLAMA_MODEL")
    ollama_timeout_seconds: int = Field(
        default=120, ge=10, le=600, validation_alias="OLLAMA_TIMEOUT_SECONDS"
    )

    # External API (Optional)
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", validation_alias="OPENAI_BASE_URL"
    )
    openai_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")

    # Generation parameters
    llm_temperature: float = Field(
        default=0.1, ge=0.0, le=1.0, validation_alias="LLM_TEMPERATURE"
    )
    llm_max_tokens: int = Field(
        default=1500, ge=128, le=8192, validation_alias="LLM_MAX_TOKENS"
    )

    # Embeddings & Vector Store
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", validation_alias="EMBEDDING_MODEL"
    )
    vector_store_backend: Literal["faiss"] = Field(
        default="faiss", validation_alias="VECTOR_STORE_BACKEND"
    )
    top_k_retrieval: int = Field(
        default=6, ge=1, le=30, validation_alias="TOP_K_RETRIEVAL"
    )
    min_similarity_score: float = Field(
        default=0.15, ge=-1.0, le=1.0, validation_alias="MIN_SIMILARITY_SCORE"
    )

    # Document Processing & Chunking
    chunk_size_words: int = Field(
        default=220, ge=50, le=1000, validation_alias="CHUNK_SIZE_WORDS"
    )
    chunk_overlap_words: int = Field(
        default=45, ge=0, le=300, validation_alias="CHUNK_OVERLAP_WORDS"
    )
    max_upload_size_mb: int = Field(
        default=50, ge=1, le=200, validation_alias="MAX_UPLOAD_SIZE_MB"
    )
    enable_ocr_fallback: bool = Field(
        default=True, validation_alias="ENABLE_OCR_FALLBACK"
    )
    tesseract_cmd: str = Field(default="", validation_alias="TESSERACT_CMD")

    # Logging
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    @field_validator("chunk_overlap_words")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size_words", 220)
        if value >= chunk_size:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")
        return value

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.vector_store_dir,
            self.database_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def mask_secret(secret: str) -> str:
        """Return a masked representation of an API key for safe logging/display."""
        if not secret:
            return "(not set)"
        if len(secret) <= 8:
            return "****"
        return f"{secret[:4]}...{secret[-4:]}"


RECOMMENDED_OLLAMA_MODELS: list[dict[str, str]] = [
    {
        "model": "qwen2.5:3b",
        "ram_requirement": "~4-8 GB RAM",
        "notes": "Fast, strong instruction following & structured extraction on CPU/16GB laptops.",
    },
    {
        "model": "llama3.2:3b",
        "ram_requirement": "~4-8 GB RAM",
        "notes": "Lightweight Meta Llama model suitable for general academic Q&A and summarization.",
    },
    {
        "model": "mistral",
        "ram_requirement": "~8-16 GB RAM",
        "notes": "Mistral 7B Instruct — high quality synthesis when 16GB+ RAM or GPU is available.",
    },
    {
        "model": "qwen2.5:7b",
        "ram_requirement": "~8-16 GB RAM",
        "notes": "Strong technical reasoning & citation compliance on capable hardware.",
    },
    {
        "model": "llama3.1:8b",
        "ram_requirement": "~10-16 GB RAM",
        "notes": "High-accuracy 8B model for detailed research synthesis.",
    },
]

RECOMMENDED_EMBEDDING_MODELS: list[dict[str, str]] = [
    {
        "model": "all-MiniLM-L6-v2",
        "dimensions": "384",
        "notes": "Default: fast, lightweight (~90 MB), strong semantic retrieval quality.",
    },
    {
        "model": "BAAI/bge-small-en-v1.5",
        "dimensions": "384",
        "notes": "High-precision academic/dense retrieval model in a compact footprint.",
    },
    {
        "model": "all-mpnet-base-v2",
        "dimensions": "768",
        "notes": "Higher semantic capacity (~420 MB), slower on CPU.",
    },
]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance and ensure data directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure application-wide logging without exposing sensitive credentials."""
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    return logging.getLogger("research_assistant")

