"""Modular LLM integration supporting local Ollama and optional external OpenAI-compatible APIs."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import requests

from config.settings import Settings

logger = logging.getLogger(__name__)


class LLMServiceError(RuntimeError):
    """Raised when an LLM provider is unavailable, misconfigured, or returns an error."""


@dataclass
class LLMResponse:
    """Standardized response container from any LLM provider."""

    content: str
    model: str
    provider: str
    latency_sec: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class BaseLLMProvider(ABC):
    """Abstract interface for LLM inference backends."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return provider identifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return active model identifier."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Check connectivity and model readiness without mutating state."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1500,
    ) -> LLMResponse:
        """Generate a chat completion for the given message sequence."""


class OllamaProvider(BaseLLMProvider):
    """Local LLM inference via Ollama HTTP REST API (no paid API key required)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        timeout_seconds: int = 120,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    def list_local_models(self) -> list[dict[str, Any]]:
        """Query Ollama /api/tags to list locally downloaded models."""
        try:
            resp = requests.get(f"{self._base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            payload = resp.json()
            return payload.get("models", [])
        except requests.RequestException as exc:
            raise LLMServiceError(
                f"Cannot connect to Ollama at {self._base_url}. "
                "Start Ollama (e.g., 'ollama serve' or launch the Ollama app). "
                f"Details: {exc}"
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            models = self.list_local_models()
        except LLMServiceError as exc:
            return False, str(exc)

        names = [m.get("name", "") for m in models]
        if not names:
            return (
                False,
                f"Ollama is running at {self._base_url}, but no models are installed. "
                f"Run: ollama pull {self._model}",
            )
        if self._model in names or any(n.split(":")[0] == self._model for n in names):
            return True, f"Ollama ready with model '{self._model}'."
        return (
            False,
            f"Ollama is running, but model '{self._model}' is not pulled. "
            f"Available: {', '.join(names)}. Run: ollama pull {self._model}",
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1500,
    ) -> LLMResponse:
        start = time.perf_counter()
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                timeout=self._timeout,
            )
            if resp.status_code == 404:
                raise LLMServiceError(
                    f"Ollama model '{self._model}' was not found. "
                    f"Download it first with: ollama pull {self._model}"
                )
            resp.raise_for_status()
            data = resp.json()
        except LLMServiceError:
            raise
        except requests.Timeout as exc:
            raise LLMServiceError(
                f"Ollama request timed out after {self._timeout}s while running '{self._model}'."
            ) from exc
        except requests.RequestException as exc:
            raise LLMServiceError(
                f"Failed to communicate with Ollama at {self._base_url}: {exc}"
            ) from exc

        content = (data.get("message") or {}).get("content", "").strip()
        if not content:
            raise LLMServiceError(
                f"Ollama returned an empty response for model '{self._model}'."
            )
        latency = round(time.perf_counter() - start, 3)
        return LLMResponse(
            content=content,
            model=self._model,
            provider=self.provider_name,
            latency_sec=latency,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """External LLM provider via OpenAI-compatible API using environment-configured keys."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout_seconds: int = 120,
    ) -> None:
        self._api_key = api_key.strip()
        self._base_url = base_url.strip().rstrip("/")
        self._model = model.strip()
        self._timeout = timeout_seconds

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    @property
    def model_name(self) -> str:
        return self._model

    def health_check(self) -> tuple[bool, str]:
        if not self._api_key:
            return (
                False,
                "External API key is not configured. Set OPENAI_API_KEY in your .env file "
                "or provide it in the session settings.",
            )
        if not self._model:
            return False, "External API model name is empty."
        return (
            True,
            f"External API configured ({self._model} @ {self._base_url}). Key: {Settings.mask_secret(self._api_key)}",
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1500,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMServiceError(
                "External LLM provider selected, but OPENAI_API_KEY is missing. "
                "Configure it in .env or switch to local Ollama."
            )
        start = time.perf_counter()
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
            )
            completion = client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            # Never echo secrets in exception messages
            err_msg = str(exc)
            if self._api_key and self._api_key in err_msg:
                err_msg = err_msg.replace(self._api_key, "[REDACTED]")
            raise LLMServiceError(
                f"External LLM API request failed ({self._model}): {err_msg}"
            ) from exc

        choice = completion.choices[0] if completion.choices else None
        content = (choice.message.content or "").strip() if choice and choice.message else ""
        if not content:
            raise LLMServiceError("External LLM API returned an empty response.")

        usage = getattr(completion, "usage", None)
        latency = round(time.perf_counter() - start, 3)
        return LLMResponse(
            content=content,
            model=self._model,
            provider=self.provider_name,
            latency_sec=latency,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        )


class LLMService:
    """Facade managing active LLM provider configuration and safe generation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_provider(
        self,
        *,
        provider: str | None = None,
        ollama_model: str | None = None,
        ollama_base_url: str | None = None,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
        openai_model: str | None = None,
    ) -> BaseLLMProvider:
        active = (provider or self.settings.llm_provider).lower()
        if active == "ollama":
            return OllamaProvider(
                base_url=ollama_base_url or self.settings.ollama_base_url,
                model=ollama_model or self.settings.ollama_model,
                timeout_seconds=self.settings.ollama_timeout_seconds,
            )
        if active == "openai_compatible":
            return OpenAICompatibleProvider(
                api_key=(
                    openai_api_key
                    if openai_api_key is not None
                    else self.settings.openai_api_key
                ),
                base_url=openai_base_url or self.settings.openai_base_url,
                model=openai_model or self.settings.openai_model,
                timeout_seconds=self.settings.ollama_timeout_seconds,
            )
        raise LLMServiceError(f"Unsupported LLM provider: {active}")

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        provider_override: BaseLLMProvider | None = None,
    ) -> LLMResponse:
        provider = provider_override or self.build_provider()
        return provider.generate(
            messages,
            temperature=(
                self.settings.llm_temperature if temperature is None else temperature
            ),
            max_tokens=self.settings.llm_max_tokens if max_tokens is None else max_tokens,
        )

